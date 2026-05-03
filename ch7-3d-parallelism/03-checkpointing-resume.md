# 03. Efficient Checkpointing 과 Resume

## 🎯 핵심 질문

- 3D parallel + ZeRO 학습에서 **모든 rank 가 동시에 checkpoint 를 저장** 할 때 storage bandwidth 가 왜 병목이 되는가?
- **Sharded checkpoint** 가 single-rank gather 보다 빠르지만, resume 시 **같은 topology** 가 필요한 trade-off 는?
- **Asynchronous checkpointing** (NVIDIA Magnum IO, PyTorch DCP async API) 이 어떻게 I/O 를 compute 와 overlap 하는가?
- **Distributed Checkpoint (DCP)** 의 **re-shard** 기능이 어떻게 다른 topology 로 resume 을 가능하게 하는가?
- 1T+ 규모 학습에서 **checkpoint 빈도와 storage 비용** 의 trade-off 는?

---

## 🔍 왜 Checkpointing 이 분산 학습의 시스템적 핵심인가

학습은 **수일~수주** 진행되며, 그 동안 hardware failure (GPU OOM, NIC fault, NVLink 오류, node power loss) 가 빈번합니다. 700-GPU 학습에서 MTBF (Mean Time Between Failures) 는 보통 **수 시간** 에 불과합니다 (Meta OPT-175B 보고: 175일 학습 중 100+ 회 restart). Checkpoint 가 없으면 **마지막 step 부터 재시작** → 막대한 compute 낭비.

Checkpoint 의 시스템적 도전:
1. **Size**: 70B model + Adam = 1.1 TB / step → 매 1000 step 저장 시 storage 폭증
2. **Bandwidth**: 모든 rank 가 동시에 write → cluster filesystem (Lustre, GPFS) 의 metadata server 마비
3. **Resume topology**: ZeRO-3 / FSDP shard 는 rank-specific → 다른 GPU 수로 resume 어려움

| Checkpoint 방식 | Size per step | Save time | Resume 유연성 | 사용 사례 |
|------------------|---------------|-----------|----------------|-----------|
| **Single-rank gather** | $16\psi$ (one file) | $\sim$10 분 (70B) | 어떤 topology 도 OK | 작은 모델 |
| **Sharded all-rank sync** | $16\psi/N$ per rank | $\sim$30 초 | 같은 $N$ 만 OK | ZeRO-3 표준 |
| **Sharded async** | $16\psi/N$ per rank | $\sim$0 (overlap) | 같은 $N$ 만 OK | production |
| **DCP re-shardable** | $16\psi/N$ per rank | $\sim$1 분 | 임의 topology | elastic 학습 |

---

## 📐 수학적 선행 조건

- **Ch5 — ZeRO/FSDP**: 각 rank 가 보유하는 shard 의 정의, sharded state_dict
- **Ch7-01 — 3D Parallelism**: rank 가 (DP, TP, PP) 좌표로 매핑되는 방식
- **OS · Filesystem**: parallel filesystem (Lustre, GPFS, S3), POSIX vs object store I/O semantics
- **CUDA stream**: pinned memory, async copy, GPU↔CPU DMA

---

## 📖 직관적 이해

### Checkpoint Topology

```
Sync all-rank (단순):
  rank 0    rank 1    rank 2    ...   rank N-1
    │         │         │                │
    ├─ shard_0  ├─ shard_1  ...           ├─ shard_{N-1}
    │         │         │                │
    └────────┴────────┴── parallel write ┘
                       │
                       ↓
                Lustre / GPFS storage
              (모든 rank 동시 write)

Async (overlap):
  Step k 끝
    │
    ├─ pinned CPU buffer 로 GPU → CPU async copy
    ├─ Step k+1 forward 시작 (GPU)
    ├─ background thread 가 CPU → disk write
    └─ Step k+10 즈음 write 완료 → metadata 갱신

Re-shardable (DCP):
  rank 가 자기 shard 의 metadata (key, offset, dtype) 도 함께 저장
  resume 시:
    new_rank = (DP', TP', PP') 좌표
    → 필요한 logical key 파악 → 여러 shard 파일에서 부분 read & concat
```

### Save Time Breakdown (70B + Adam, 16 GPU FSDP)

| 단계 | Sync | Async |
|------|------|-------|
| GPU → CPU copy | 5 초 | 0 초 (overlapped) |
| CPU → disk write | 25 초 | 0 초 (overlapped) |
| Metadata sync | 0.5 초 | 0.5 초 |
| **Total stall** | **30.5 초** | **0.5 초** |

(매 1000 step ≈ 5 분 마다 30 초 → 10% throughput 손실 vs async 1.7%)

---

## ✏️ 엄밀한 정의

### 정의 7.3.1 — Sharded State Dict

Rank $r$ 의 sharded state dict $S_r = \{(k, v_r^k)\}$ 에서 $k$ 는 logical parameter key (예: `transformer.h.0.attn.c_attn.weight`), $v_r^k$ 는 그 key 의 rank $r$ 에 할당된 shard tensor.

**Invariant**: $\bigsqcup_r v_r^k = $ logical full tensor (rank 들의 union 이 원본 복원).

### 정의 7.3.2 — Synchronous Checkpoint

`torch.distributed.barrier()` 후 모든 rank 가 동시에 자기 shard 를 저장. Save 동안 **모든 rank 가 stall** (compute 0).

### 정의 7.3.3 — Asynchronous Checkpoint

```
1. forward/backward 끝
2. state_dict 를 pinned CPU memory 로 async copy (GPU stream A)
3. compute stream B 는 다음 step 진행
4. CPU thread 가 background 에서 disk write
5. 다음 checkpoint trigger 전 완료 보장
```

### 정의 7.3.4 — Distributed Checkpoint (DCP) Re-Shard

Save 시 각 shard tensor 에 `chunk_offset`, `chunk_size`, `total_size` metadata 포함. Resume 시 새 topology 의 각 rank 가 자기에게 필요한 byte range 만 여러 shard 파일에서 partial read.

---

## 🔬 정리와 증명

### 정리 7.3.1 — Sharded Checkpoint 의 wall-clock 절감

**정리**. $N$ rank, model size $\Psi$, storage aggregate bandwidth $B_\text{agg}$ 일 때:
- Single-rank: $T_\text{single} = \Psi / B_\text{single}$ ($B_\text{single}$ ≪ $B_\text{agg}$)
- Sharded sync: $T_\text{sharded} = (\Psi/N) / (B_\text{agg}/N) = \Psi / B_\text{agg}$

따라서 $T_\text{sharded} / T_\text{single} = B_\text{single} / B_\text{agg}$, 보통 $1/N$ 까지 가능.

**증명**. Single-rank 은 한 process 가 전체 $\Psi$ byte 를 자기 NIC 한 줄로 → bandwidth $B_\text{single}$ 한정. Sharded 는 모든 rank 가 자기 shard $\Psi/N$ 를 자기 NIC 로 동시 → aggregate $B_\text{agg} = N \cdot B_\text{single}$ (parallel filesystem 가정). $\square$

### 정리 7.3.2 — Async Overlap 의 안전성

**정리**. Async checkpoint 가 다음 step 의 weight 를 corrupt 하지 않으려면, **CPU buffer 는 GPU 에서 분리된 영역** 이어야 한다.

**증명**. 만약 GPU memory 를 직접 disk 로 write 하면, optimizer step 이 그 buffer 를 in-place 갱신하는 순간 race → corrupted checkpoint. 따라서 (1) GPU → pinned CPU buffer 로 snapshot, (2) optimizer step 은 GPU 에서 자유로 진행, (3) CPU buffer 는 disk write 완료까지 보존. $\square$

---

## 💻 NumPy / PyTorch / DeepSpeed 구현 검증

### 실험 1 — Synchronous FSDP Checkpoint Save Time

```python
import torch, time
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import StateDictType, FullStateDictConfig

# rank 0 에 모든 weight gather (single-rank style)
def save_full(model, path, rank):
    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, cfg):
        sd = model.state_dict()
        if rank == 0:
            torch.save(sd, path)
    dist.barrier()

# 각 rank 가 자기 shard 만 저장 (sharded style)
def save_sharded(model, path_prefix, rank):
    with FSDP.state_dict_type(model, StateDictType.SHARDED_STATE_DICT):
        sd = model.state_dict()
        torch.save(sd, f"{path_prefix}.rank{rank}.pt")
    dist.barrier()

# 측정 (예: 7B 모델, 8 GPU)
# save_full     → 약 60 초 (rank 0 이 56GB 를 single NIC 로 write)
# save_sharded  → 약 8 초  (각 rank 가 7GB 를 동시에 write)
```

### 실험 2 — DCP Distributed Checkpoint API

```python
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import get_state_dict, set_state_dict

# Save (모든 rank 동시 호출, DCP 가 metadata 생성)
def save_dcp(model, optim, ckpt_dir):
    state = {"model": get_state_dict(model)[0], "optim": get_state_dict(model, optim)[1]}
    dcp.save(state_dict=state, checkpoint_id=ckpt_dir)

# Load (다른 topology 로도 resume 가능)
def load_dcp(model, optim, ckpt_dir):
    state = {"model": get_state_dict(model)[0], "optim": get_state_dict(model, optim)[1]}
    dcp.load(state_dict=state, checkpoint_id=ckpt_dir)
    set_state_dict(model, optim, model_state_dict=state["model"], optim_state_dict=state["optim"])

# 8 GPU 로 save → 4 GPU 로 load (각 rank 가 partial read & concat)
# DCP 가 자동으로 re-shard
```

### 실험 3 — Async Checkpoint 의 Compute Overlap

```python
import threading

class AsyncCheckpointer:
    def __init__(self, ckpt_dir):
        self.ckpt_dir = ckpt_dir
        self.thread = None

    def save_async(self, model, step):
        # 1. GPU state → pinned CPU
        cpu_state = {k: v.detach().to("cpu", non_blocking=True) for k, v in model.state_dict().items()}
        torch.cuda.synchronize()  # async copy 완료 보장

        # 2. background thread 로 disk write
        if self.thread is not None:
            self.thread.join()  # 이전 save 완료 대기
        self.thread = threading.Thread(
            target=lambda: torch.save(cpu_state, f"{self.ckpt_dir}/step_{step}.pt")
        )
        self.thread.start()
        # 즉시 return → 다음 step compute 시작 가능

ckpt = AsyncCheckpointer("./ckpts")
for step in range(10000):
    train_one_step(model)
    if step % 1000 == 0:
        ckpt.save_async(model, step)   # ~ms 만에 return
```

### 실험 4 — Storage Bandwidth Profiling

```python
# Lustre / GPFS / S3 mock benchmark
import time, os, numpy as np

def benchmark_save(buffer_GB, n_writers, path_pattern):
    """n_writers 개 process 가 buffer_GB GB 씩 동시 write"""
    data = np.zeros(int(buffer_GB * 1e9 // 8), dtype=np.float64)

    def worker(rank):
        t0 = time.time()
        np.save(path_pattern.format(rank), data)
        return time.time() - t0

    # 실측: 단일 rank → 1.5 GB/s, 8 rank parallel → 10 GB/s
    # → bandwidth scaling factor 가 0.83 (linear 의 83%)
    # parallel filesystem 의 metadata server contention 때문

# Lustre/GPFS: aggregate BW ~10-50 GB/s (cluster size 따라)
# S3: 단일 multipart upload ~100 MB/s, 멀티-thread 1-3 GB/s
# Local NVMe: 단일 disk ~5 GB/s, RAID 10-30 GB/s
```

---

## 🔗 실전 활용

| 학습 시나리오 | 권장 checkpoint 방식 | 빈도 | 특이사항 |
|---------------|------------------------|------|----------|
| **< 7B 모델, 단일 node** | `torch.save` 단순 | 매 epoch | Single-rank OK |
| **7-70B, 8-32 GPU** | FSDP `SHARDED_STATE_DICT` | 매 1000-5000 step | Same-topology resume |
| **70B+, 100+ GPU** | DCP async | 매 500-2000 step | NVMe local cache + S3 sync |
| **Spot instance / preemptible** | DCP async + frequent | 매 100 step | preemption 대비 |
| **Elastic (node 변동)** | DCP re-shardable + checkpoint version | 매 1000 step | Node 추가/제거 후 resume |

**Production tip**: NVIDIA Magnum IO + GDS (GPU Direct Storage) 사용 시 GPU memory 에서 NVMe 로 직접 write (CPU bypass) → 50% 더 빠름.

---

## ⚖️ 가정과 한계

| 항목 | 한계 |
|------|------|
| Sharded sync | resume 시 같은 topology (DP × TP × PP) 필수 |
| Async | CPU memory 2× 필요 (snapshot buffer) |
| DCP re-shard | metadata overhead, partial read 의 random I/O 비효율 |
| Storage cost | 1T params × 매 1000 step × 1주 = PB-scale |
| Network | inter-region replication 시 latency, eventual consistency |

---

## 📌 핵심 정리

$$
\boxed{\;T_\text{sharded async} \approx 0,\quad T_\text{sync sharded} = \Psi / B_\text{agg},\quad T_\text{single} = \Psi / B_\text{single}\;}
$$

| 방식 | save time | resume topology | 구현 복잡도 |
|------|-----------|-----------------|-------------|
| Sync full | $O(\Psi/B_\text{single})$ | 임의 | 단순 |
| Sync sharded | $O(\Psi/B_\text{agg})$ | 동일 | 중간 |
| Async sharded | $O(0)$ overlap | 동일 | 복잡 |
| DCP re-shard | $O(\Psi/B_\text{agg})$ | 임의 | 복잡 |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)
70B 모델 (FP16 + Adam = 1.12 TB) 을 16 GPU FSDP 로 학습 중. Sharded sync save 의 per-rank write 양과 single-rank save 의 single-NIC 부담을 비교하라. Lustre aggregate BW = 20 GB/s 가정.

<details>
<summary>해설</summary>

Per-rank shard = $1.12 \text{ TB} / 16 = 70 \text{ GB}$. 16 rank 동시 write → aggregate 20 GB/s 분배 (각 rank 약 1.25 GB/s) → save time = $70 / 1.25 \approx 56$ 초.

Single-rank: $1.12 \text{ TB}$ 를 single NIC (보통 100 Gbps = 12.5 GB/s) → $1.12 \times 1024 / 12.5 \approx 92$ 초. 그러나 metadata 서버 부담 등으로 실제 5-10 분 발생 빈번.

→ Sharded 가 약 1.6× 빠름 (filesystem aggregate BW 가 single NIC 보다 큰 비율 만큼).

</details>

### 문제 2 (심화)
Async checkpoint 가 안전하려면 GPU snapshot 후 optimizer step 까지 CPU buffer 가 보존되어야 한다. Pin memory 사용량을 계산하고, 동시에 진행 중인 async write 가 N 개 일 때 메모리 footprint 를 추정하라.

<details>
<summary>해설</summary>

70B 모델 sharded (16 GPU) → per-rank 70 GB. CPU pinned buffer 도 70 GB 필요 (per rank). 동시 N=2 (이전 + 현재) 라면 140 GB CPU memory.

Production 에서는 보통 host RAM 256-512 GB 이므로 N=2-3 까지 가능. 더 많이 쌓이면 backpressure (이전 write 완료 대기). NVIDIA GDS 사용 시 CPU buffer 우회 가능.

</details>

### 문제 3 (논문 비평)
DCP 의 re-shard 기능은 "어떤 topology 로든 resume 가능" 을 약속한다. 그러나 실제로는 (1) PP stage 분할 변경 시 layer assignment 가 다름, (2) MoE expert 수 변경 시 routing 깨짐, 등의 실패 모드가 있다. 이러한 한계를 정리하고, 어떤 변경은 안전하고 어떤 변경은 위험한지 분류하라.

<details>
<summary>해설</summary>

**안전한 변경**:
- DP degree 변경 (예: 16 → 8) — 같은 model 의 grad accum 만 달라짐
- ZeRO stage 변경 (예: ZeRO-3 → ZeRO-2) — sharding 만 다름

**위험한 변경**:
- TP degree 변경 — Megatron MLP/Attention 의 column/row split 이 달라짐 (수학적으로는 가능하지만 numeric drift)
- PP stage 수 변경 — layer assignment 가 달라져 weight 의 logical 위치가 바뀔 수 있음
- MoE expert 수 변경 — routing 자체가 다른 모델 → resume 불가, fine-tune 으로 봐야 함
- Vocab size 변경 — embedding 의 row 수 변경 → manual zero-pad 또는 truncate 필요

따라서 DCP 의 "topology-agnostic" 은 사실 "DP/ZeRO-stage 변경" 에만 안전하고, 모델 구조에 영향을 주는 축 (TP, PP, MoE) 변경은 별도 conversion 필요. 이런 한계는 elastic 학습의 진짜 어려움을 보여준다.

</details>

---

<div align="center">

[◀ 이전: 02. MoE Expert Parallelism](./02-moe-expert-parallelism.md) | [📚 README](../README.md) | [다음: 04. Failure Recovery — Elastic Training ▶](./04-elastic-training.md)

</div>
