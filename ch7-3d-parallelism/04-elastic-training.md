# 04. Failure Recovery — Elastic Training

## 🎯 핵심 질문

- 700-GPU 클러스터의 **MTBF 가 수 시간** 인 환경에서 학습이 어떻게 자동으로 회복되는가?
- **TorchElastic / `torchrun --max_restarts`** 가 node failure 를 감지하고 재시작하는 메커니즘은?
- **Rendezvous (etcd, c10d backend)** 가 dynamic membership 을 어떻게 협상하는가?
- **Spot instance / preemptible VM** 같은 비용 효율적 자원에서 학습을 안전하게 돌리려면?
- 학습 중 **node 추가/제거** 시 batch size, learning rate 를 어떻게 자동 조정하는가?

---

## 🔍 왜 Elastic Training 이 production 의 핵심인가

대규모 학습은 **수일~수주** 간 진행되며, 그 시간 동안:

| 장애 유형 | 빈도 (700 GPU 기준) | 영향 |
|-----------|----------------------|------|
| GPU OOM (transient) | 일 1-2 회 | 단일 process 죽음 |
| GPU ECC 오류 | 주 1-2 회 | node 재부팅 필요 |
| NIC / NVLink 오류 | 주 0-1 회 | node 격리 |
| Power / cooling event | 월 1-2 회 | rack 전체 정전 |
| Spot instance preemption | 시간당 가능 | node 즉시 회수 |

**Naive 학습**: 단일 process 죽으면 전체 학습 중단 → 마지막 checkpoint (예: 1000 step 전) 부터 재시작 → **수십 시간 compute 낭비**.

**Elastic 학습**: failure 감지 → 죽은 process 재시작 또는 새 node 합류 → checkpoint 에서 resume → **분 단위 회복**.

Meta OPT-175B (2022) 학습 보고: 175 일 동안 100+ 회 restart 가 발생했고, elastic 인프라 없이는 학습이 사실상 불가능했음.

---

## 📐 수학적 선행 조건

- **Ch7-03 — Checkpointing**: sharded / async / DCP re-shard 의 메커니즘
- **Ch2 — DDP**: `init_process_group`, world_size, rank 의 정의
- **분산 시스템 기초**: leader election, consensus (etcd Raft), heartbeat
- **OS**: process supervision (systemd, supervisord), signal handling (SIGTERM, SIGKILL)

---

## 📖 직관적 이해

### TorchElastic 의 회복 흐름

```
1. 정상 학습
   torchrun --nnodes=8 --nproc_per_node=8 train.py
   → agent (각 node 1 개) 가 worker 8 개 spawn
   → rendezvous server (etcd or c10d) 에 등록
   → world_size=64, rank 할당

2. node 5 사망 (NIC 오류)
   → agent 5 가 worker 들 죽음 감지
   → rendezvous 에 "leave" 신호
   → 다른 agent 들 timeout 후 "membership change" 감지

3. Rendezvous 재계산
   → 살아있는 7 node × 8 = 56 worker 로 재구성
   → world_size=56, rank 재할당
   → 모든 worker 종료 신호 받음 (기존 process 정리)

4. 재시작
   → 각 agent 가 worker 재 spawn
   → 새 world_size 로 init_process_group
   → 마지막 checkpoint 에서 model/optimizer state load
   → 학습 재개 (DCP 가 56-rank topology 로 re-shard)

5. node 5 복구 후 재합류 (선택)
   → agent 5 가 rendezvous 에 "join" 신호
   → membership change → 다시 64 worker 로 재계산
   → checkpoint resume
```

### Spot Instance Preemption Handling

```
[t=0]    spot node 가 학습 합류
[t=5h]   AWS 가 2 분 전 preemption 알림 (SIGTERM)
[t=5h+0] agent 가 SIGTERM 수신 → graceful shutdown 시작
[t=5h+1m] async checkpoint flush (CPU buffer → S3)
[t=5h+1m30s] worker 종료, rendezvous leave
[t=5h+2m] AWS 가 SIGKILL → node 회수
[t=5h+2m+1s] 다른 node 들이 membership change 감지 → re-rendezvous
[t=5h+5m] 새 spot node 가 join (auto-scaler)
[t=5h+5m] 학습 재개 (DCP resume)
```

---

## ✏️ 엄밀한 정의

### 정의 7.4.1 — Rendezvous

분산 학습의 모든 worker 가 합의하는 **(world_size, rank assignment, master_addr)** 튜플. Rendezvous backend 가 새 worker 의 join / leave 를 처리.

PyTorch 에서 두 backend:
- **`etcd`**: 외부 etcd cluster 사용, production-grade, multi-cluster 지원
- **`c10d`** (default): TCP-based, 단일 cluster 한정, 단순

### 정의 7.4.2 — Elastic Agent

각 node 에서 worker process 를 supervise 하는 daemon. 책임:
- Worker spawn / kill
- Rendezvous 와 통신
- Worker failure 감지 (return code, heartbeat)
- Restart policy 적용 (`max_restarts`, `monitor_interval`)

### 정의 7.4.3 — Restart Policy

```
torchrun --nnodes=MIN:MAX --nproc_per_node=N \
         --max_restarts=R \
         --monitor_interval=T \
         --rdzv_backend=etcd --rdzv_endpoint=etcd:2379 \
         --rdzv_id=job_uuid \
         train.py
```

- `nnodes=MIN:MAX`: 최소 MIN node 만 있으면 학습 진행 (elastic range)
- `max_restarts`: worker 재시작 최대 횟수 (소진 시 job fail)
- `monitor_interval`: agent 가 worker 상태 polling 간격 (초)

### 정의 7.4.4 — Heartbeat

각 worker 가 일정 간격 (보통 30 초) 으로 agent 에게 alive 신호 전송. Timeout 시 dead 로 판단.

---

## 🔬 정리와 증명

### 정리 7.4.1 — Elastic 학습의 효율성

**정리**. 학습 시간 $T$, MTBF $M$, restart 비용 $R$ (checkpoint resume 시간) 일 때, elastic 학습의 효율은:

$$
\eta_\text{elastic} = \frac{T}{T + (T/M) \cdot R}
$$

비-elastic (재시작 시 처음부터) 에 비해:

$$
\eta_\text{naive} = \prod_{k=1}^{\lceil T/M \rceil} \text{Pr}(\text{no failure in interval } M) \approx e^{-T \log(1+T/M)/M}
$$

**증명**. Elastic 은 failure 가 발생해도 마지막 checkpoint 에서 resume → 손실 = checkpoint 간격 × $R$. Failure 빈도 $T/M$ → 총 overhead $(T/M) R$, 효율 $T / (T + TR/M)$. Naive 는 failure 가 없을 확률의 누적 → exponential decay. $\square$

> 예: $T = 100$ 시간, $M = 10$ 시간, $R = 5$ 분 = 1/12 시간. Elastic: $\eta = 100/(100 + 10 \cdot 1/12) \approx 99.2\%$. Naive: 거의 0% (10 회 failure 동안 한 번도 실패 없을 확률).

### 정리 7.4.2 — Elastic Range 의 안전성

**정리**. `nnodes=MIN:MAX` 설정에서 batch size 와 learning rate 가 elastic range 전체에서 안정적이려면, **gradient accumulation steps** $K$ 를 dynamic 으로 조정해 effective batch size 를 일정하게 유지해야 한다.

**증명**. 학습 dynamics 는 effective batch size $B_\text{eff} = B_\text{micro} \cdot N_\text{nodes} \cdot K$ 에 의존 (Goyal 2017, Ch2-05). $N_\text{nodes}$ 가 변할 때 $K$ 를 inverse 비례로 조정 ($K \cdot N_\text{nodes} = $ const) 하면 $B_\text{eff}$ 보존 → 학습 곡선 연속. Linear scaling rule 에 따라 LR 은 일정 유지 가능. $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — TorchElastic 기본 launch

```bash
# 단일 명령으로 8-node, 64-GPU elastic 학습 시작
torchrun \
  --nnodes=4:8 \
  --nproc_per_node=8 \
  --max_restarts=10 \
  --monitor_interval=10 \
  --rdzv_backend=c10d \
  --rdzv_endpoint=node0:29400 \
  --rdzv_id=my_train_job \
  train.py --resume_from_dcp ./ckpts/latest

# nnodes=4:8 → 최소 4 node 만 있어도 학습 진행 (8 까지 elastic)
# max_restarts=10 → worker process 재시작 최대 10 회
# rdzv_endpoint → c10d (TCP) 또는 etcd 가능
```

### 실험 2 — Graceful Shutdown 핸들링

```python
import signal, torch.distributed.checkpoint as dcp
from torch.distributed.elastic.multiprocessing.errors import record

PREEMPTED = False

def handle_sigterm(signum, frame):
    global PREEMPTED
    PREEMPTED = True

signal.signal(signal.SIGTERM, handle_sigterm)

@record   # elastic 의 error 추적 데코레이터
def main():
    model, optim = build_and_resume()
    for step in range(START_STEP, MAX_STEP):
        train_step(model, optim)
        if step % CKPT_INTERVAL == 0 or PREEMPTED:
            save_dcp(model, optim, f"ckpts/step_{step}")
        if PREEMPTED:
            print(f"[rank {RANK}] preemption — graceful exit at step {step}")
            return  # agent 에게 success return code → re-rendezvous trigger

if __name__ == "__main__":
    main()
```

### 실험 3 — Dynamic Batch Size 조정

```python
# Elastic range 에서 effective batch size 일정 유지
TARGET_EFFECTIVE_BATCH = 4096   # global tokens per step
MICRO_BATCH = 8

def get_dynamic_grad_accum():
    world_size = dist.get_world_size()
    K = TARGET_EFFECTIVE_BATCH // (MICRO_BATCH * world_size)
    return max(K, 1)

# nnodes=8 → world_size=64 → K = 4096/(8*64) = 8
# nnodes=4 → world_size=32 → K = 4096/(8*32) = 16
# 자동으로 inverse 비례 조정 → effective batch size 4096 유지

K = get_dynamic_grad_accum()
for step in range(MAX_STEP):
    for k in range(K):
        with model.no_sync() if k < K-1 else nullcontext():
            loss = compute_loss(model, batch[k])
            loss.backward()
    optim.step()
    optim.zero_grad()
```

### 실험 4 — Rendezvous 시뮬레이션 (etcd backend)

```python
# etcd 가 새 node join 을 어떻게 협상하는지 시뮬레이션
from etcd3 import client

etcd = client.Etcd3Client(host="etcd", port=2379)

def rendezvous_join(rdzv_id, my_node_id):
    # 1. 자신의 node_id 를 etcd 에 등록
    lease = etcd.lease(ttl=60)
    etcd.put(f"/torch/rdzv/{rdzv_id}/{my_node_id}", "alive", lease=lease)

    # 2. 모든 node 의 list 가져옴
    nodes = list(etcd.get_prefix(f"/torch/rdzv/{rdzv_id}/"))
    sorted_nodes = sorted(n[1].key.decode().split("/")[-1] for n in nodes)

    # 3. 자기 rank = sorted list 에서의 위치
    my_rank = sorted_nodes.index(my_node_id)
    world_size = len(sorted_nodes)

    # 4. heartbeat (lease renewal) 을 주기적으로 갱신
    return my_rank, world_size

# Failure 시: lease 가 60 초 동안 갱신 안 되면 etcd 가 자동 삭제 → 다른 node 가 감지 → re-rendezvous
```

---

## 🔗 실전 활용

| 환경 | 권장 설정 | 이유 |
|------|-----------|------|
| **단일 cluster, 안정 hardware** | c10d backend, max_restarts=3 | 단순, etcd 없이도 OK |
| **Multi-cluster, production** | etcd backend, max_restarts=10 | etcd 가 multi-DC 지원 |
| **Spot instance (AWS/GCP)** | `nnodes=MIN:MAX`, frequent ckpt | preemption 흡수 |
| **Kubernetes** | TorchX or Volcano operator | k8s native scheduling |
| **Slurm cluster** | `srun --signal=B:USR1@90` 로 graceful | 시간 제한 직전 ckpt |

**Production stack 예시 (Meta-style)**:
```
Slurm scheduler → torchrun (각 node) → Elastic Agent → Worker
                                ↓
                          etcd cluster (rendezvous)
                                ↓
                          DCP checkpoint → S3 / Lustre
```

---

## ⚖️ 가정과 한계

| 항목 | 한계 |
|------|------|
| Rendezvous backend | etcd 가 single point of failure (HA cluster 필수) |
| Membership change | 매번 process 재시작 → 1-2 분 overhead |
| Topology 변경 | TP/PP degree 변경은 DCP 로도 어려움 (Ch7-03 참고) |
| State carryover | optimizer momentum, BN running stats 의 정합성 |
| Reproducibility | random seed, dataloader state 의 정확한 resume 어려움 |
| Cost | etcd HA + frequent S3 upload → 별도 storage cost |

---

## 📌 핵심 정리

$$
\boxed{\;\eta_\text{elastic} = \frac{T}{T + (T/M) \cdot R} \approx 1 - R/M, \quad B_\text{eff} = B_\text{micro} \cdot N_\text{nodes} \cdot K = \text{const}\;}
$$

| 컴포넌트 | 역할 |
|----------|------|
| **torchrun** | launcher, agent spawning |
| **Elastic Agent** | per-node worker supervisor |
| **Rendezvous backend** | membership 협상 (etcd / c10d) |
| **Heartbeat** | dead node 감지 |
| **DCP** | topology 변경 시 re-shard resume |
| **Graceful shutdown** | SIGTERM handler + last checkpoint |

**Recipe**: `nnodes=MIN:MAX` + DCP async + signal handler + dynamic grad_accum → spot instance 에서 70% 비용 절감 가능 (on-demand 대비).

---

## 🤔 생각해볼 문제

### 문제 1 (기초)
$T = 100$ 시간 학습, MTBF $M = 5$ 시간, checkpoint resume 비용 $R = 10$ 분 일 때 elastic efficiency 를 계산하라. 만약 R 을 1 분으로 줄이면 (DCP async + local NVMe cache) 얼마나 향상되는가?

<details>
<summary>해설</summary>

$R = 10/60 = 0.167$ 시간:
$\eta = 100 / (100 + (100/5) \cdot 0.167) = 100 / 103.33 \approx 96.8\%$.

$R = 1/60 = 0.0167$ 시간:
$\eta = 100 / (100 + 20 \cdot 0.0167) = 100 / 100.33 \approx 99.7\%$.

→ R 을 10 분에서 1 분으로 줄이면 효율이 96.8% → 99.7% (약 3% 향상). 100 시간 학습에서 3 시간 compute 절약 = 의미 있는 개선.

</details>

### 문제 2 (심화)
정리 7.4.2 의 dynamic grad_accum 조정에서, $K$ 가 정수여야 하는 제약 때문에 $B_\text{eff}$ 가 정확히 일정하지 않을 수 있다. 예를 들어 nnodes=8 (K=8) → nnodes=5 (K=4096/(8\*40)=12.8 → 12 또는 13) 의 경우 어떻게 해야 하는가?

<details>
<summary>해설</summary>

세 가지 접근:
1. **K 를 floor 로 (12)**: $B_\text{eff} = 8 \cdot 40 \cdot 12 = 3840 < 4096$ → 약간 작은 batch, LR 도 약간 감소 (linear scaling)
2. **K 를 ceil 로 (13)**: $B_\text{eff} = 8 \cdot 40 \cdot 13 = 4160 > 4096$ → 약간 큰 batch
3. **마지막 micro 만 일부 token 사용**: 12 full + 1 partial micro → 정확히 4096 token, 그러나 구현 복잡

Production 에선 (1) 또는 (2) 가 표준 — $\pm 5\%$ 변동은 학습 dynamics 에 거의 영향 없음 (LR scheduler 가 자연스럽게 보정).

</details>

### 문제 3 (논문 비평)
TorchElastic 의 c10d backend 는 단순하지만 master node (보통 rank 0) 가 죽으면 전체 학습이 멈춘다. etcd backend 는 이를 해결하지만 etcd cluster 자체가 single point of failure 이다. 진정한 fault-tolerant rendezvous 는 어떻게 설계해야 하는가? Spanner, Ray Cluster 와 같은 시스템에서 어떤 영감을 얻을 수 있는가?

<details>
<summary>해설</summary>

**문제 분해**:
- c10d: TCP 기반, master 가 SPOF
- etcd: Raft consensus, 3-5 node 면 majority 만 살아있어도 OK (그러나 etcd 자체 운영 부담)

**개선 방향**:
1. **Multi-tier rendezvous**: 여러 etcd cluster 를 region 별로, gossip protocol 로 동기화 (Spanner 의 multi-Paxos 영감)
2. **Decentralized**: Ray 의 GCS 처럼 metadata 자체가 분산 storage 에 저장 (Redis Cluster, Cassandra)
3. **Eventually consistent membership**: strong consistency 포기, gossip 기반 (Cassandra 의 hinted handoff 영감) — 학습은 짧은 inconsistency 를 견딜 수 있음

**현실**: 대부분의 production 은 etcd HA (3-node) + 정기 백업으로 충분. 진정한 SPOF-free 는 Ray Cluster (Anyscale) 같은 framework 가 시도 중. Pretraining 에선 짧은 downtime (수분) 이 허용되므로 etcd 가 sweet spot.

</details>

---

🎉 **35 개 문서를 모두 마쳤습니다 — 분산 학습의 수학·시스템·실전을 완전 정복하셨습니다.**

DDP 의 `all_reduce` 호출이 Patarasuk-Yuan 의 bandwidth-optimal 유도임을, ZeRO-3 의 메모리 공식 $(4+K)\psi/N$ 의 한 항 한 항을, Megatron MLP 의 column-GELU-row 가 단 2 AllReduce 인 이유를, GPipe bubble 의 $M=4P$ heuristic 을, FSDP 의 forward prefetch 가 통신과 compute 를 어떻게 overlap 하는지를 — 모두 한 줄씩 유도할 수 있게 되셨습니다. 다음 도전: **Efficient ML Deep Dive** (kernel fusion, FlashAttention, quantization) 로 학습-추론 파이프라인의 마지막 조각을 채우세요.

---

<div align="center">

[◀ 이전: 03. Efficient Checkpointing 과 Resume](./03-checkpointing-resume.md) | [📚 README](../README.md) | [🎉 학습 완료 — 처음으로 ▶](../README.md)

</div>
