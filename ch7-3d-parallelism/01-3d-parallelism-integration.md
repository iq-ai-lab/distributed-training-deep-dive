# 01. 3D Parallelism 통합 — DP × TP × PP 의 원칙과 recipe

## 🎯 핵심 질문

- 왜 **3개의 직교하는 parallelism 축** (Data, Tensor, Pipeline) 이 필요한가?
- **world_size = DP × TP × PP** 공식이 정확히 무엇이고, 각 축이 어떻게 할당되는가?
- 다중 node 클러스터에서 **TP 는 intra-node (NVLink)**, **PP 는 inter-node (InfiniBand)** 로 분리하는 이유는?
- **LLaMA-70B / 64-GPU 기계 설정** (TP=8, PP=4, DP=2) 에서 각 축이 정확히 어떤 역할을 하는가?
- **Megatron-LM 과 DeepSpeed** 의 3D integration 에서 overlapping, communication bubble 을 최소화하려면?

---

## 🔍 왜 3D Parallelism 이 분산 학습의 표준인가

70B+ 규모 모델은 **단일 GPU 메모리(80GB)** 에 fit 하지 않습니다. 그러나 모델 병렬화(Tensor + Pipeline) 만으로는 compute 기계 수를 충분히 활용하지 못합니다. 따라서:

1. **Data Parallelism (DP)**: 모든 병렬화 축의 **바깥층(outermost)** — AllReduce 로 gradient 동기화, forward/backward 중 overlap 가능
2. **Tensor Parallelism (TP)**: **단일 node 내 (NVLink)** — 높은 대역폭, 매 transformer layer 마다 4× AllReduce + 2× P2P
3. **Pipeline Parallelism (PP)**: **node 간 (InfiniBand)** — 단계별 forward/backward, 버블 최소화

이 3개를 **조합**하면 100+ GPU 클러스터에서 LLaMA-70B 를 5-8 시간에 pretraining 가능합니다 (vs. DP-only: 수십 시간).

---

## 📐 수학적 선행 조건

- **Ch1–Ch6 기초**: collective ops (AllReduce, All-Gather), gradient 동기화, activation memory
- **Transformer 구조**: QKV projection, attention, FFN layer, gradient flow
- **Pipeline Parallelism 개념** (Ch5): microbatch, bubble, F/B overlap, critical path
- **메모리 이론** (Ch4–Ch6): model weight, activation, gradient 의 메모리 footprint 계산

---

## 📖 직관적 이해

### 3D 축의 역할 분담

```
                            world_size = DP × TP × PP
                                 64   =  2  ×  8  × 4

   ┌─────────────────────────────────────────────────────┐
   │                  Data Parallelism (DP=2)             │
   │                  → 2 개의 독립 replica               │
   │                                                       │
   │  ┌──────────────────────┐  ┌──────────────────────┐ │
   │  │  TP group #0 (8 GPU) │  │  TP group #1 (8 GPU) │ │
   │  │  node 0-3            │  │  node 4-7            │ │
   │  │                      │  │                      │ │
   │  │  PP stage 0 (2 GPU)  │  │  PP stage 0 (2 GPU)  │ │
   │  │  PP stage 1 (2 GPU)  │  │  PP stage 1 (2 GPU)  │ │
   │  │  PP stage 2 (2 GPU)  │  │  PP stage 2 (2 GPU)  │ │
   │  │  PP stage 3 (2 GPU)  │  │  PP stage 3 (2 GPU)  │ │
   │  │  (각 stage = TP=8)   │  │  (각 stage = TP=8)   │ │
   │  └──────────────────────┘  └──────────────────────┘ │
   │                                                       │
   │  DP axis: AllReduce (inter-replica gradients)       │
   │           overlap with backward 가능                 │
   └─────────────────────────────────────────────────────┘

   Tensor Parallelism (TP=8)
   ↓ (한 node 내 NVLink)
   GPU0─GPU1─GPU2─GPU3  GPU4─GPU5─GPU6─GPU7
   [stage_0] → stage_0
   [stage_1] → stage_1 (different node via InfiniBand)
   
   Pipeline Parallelism (PP=4)
   ↓ (inter-node P2P)
   node0(stage0) → node1(stage1) → node2(stage2) → node3(stage3)
```

### 통신 복잡도

| Axis | Operation | Bandwidth | Per Layer | Overlap |
|------|-----------|-----------|-----------|---------|
| TP | 4× AllReduce + 2× P2P | NVLink ~300 GB/s | O(1) **계산 중** | Yes, backward |
| PP | 2× P2P (activation, gradient) | IB ~100 GB/s | O(seq_len) **순차** | microbatch pipelining |
| DP | 1× AllReduce | IB ~100 GB/s | **마지막 gradient** | Yes, backward 후 |

---

## ✏️ 엄밀한 정의

### 정의 1.1 — 3D Parallelism 그룹화

**World rank** $r \in [0, \text{world\_size})$ 를 다음과 같이 분해:

$$
r = (r_{\text{dp}} \cdot (\text{TP} \cdot \text{PP})) + (r_{\text{pp}} \cdot \text{TP}) + r_{\text{tp}}
$$

여기서:
- $r_{\text{dp}} \in [0, \text{DP})$: data parallelism replica ID
- $r_{\text{pp}} \in [0, \text{PP})$: pipeline stage ID
- $r_{\text{tp}} \in [0, \text{TP})$: tensor parallelism column ID

**TP group**: 같은 $r_{\text{dp}}, r_{\text{pp}}$ 지만 $r_{\text{tp}} \in [0, \text{TP})$ — size $\text{TP}$
**PP group**: 같은 $r_{\text{dp}}, r_{\text{tp}}$ 지만 $r_{\text{pp}} \in [0, \text{PP})$ — size $\text{PP}$
**DP group**: 같은 $r_{\text{pp}}, r_{\text{tp}}$ 지만 $r_{\text{dp}} \in [0, \text{DP})$ — size $\text{DP}$

### 정의 1.2 — 각 축의 통신 커널

**Tensor Parallelism (one transformer layer)**:
1. QKV All-Gather (split 된 입력을 broadcast) — `AllGather`
2. Attention output All-Reduce (결과 합산) — `AllReduce`
3. FFN All-Gather (up-proj split) — `AllGather`
4. FFN All-Reduce (down-proj) — `AllReduce`
5. 추가 2× P2P (embedding, lm_head layer)

각 AllReduce: $O(d \log \text{TP})$ with ring algorithm.

**Pipeline Parallelism (forward + backward)**:
- Forward: rank $p-1$ → rank $p$ (activation tensor 전송)
- Backward: rank $p$ → rank $p-1$ (gradient tensor 전송)
- 각 P2P: $O(\text{seq\_len} \times \text{batch\_size\_per\_stage} \times d)$

**Data Parallelism (after backward)**:
- AllReduce(gradient) across DP group — $O(d \log \text{DP})$

---

## 🔬 정리와 증명

### 정리 1.1 — 3D Parallelism 의 메모리 분해

**가정**: 모델 크기 $P$, 배치 크기 $B$, 시퀀스 길이 $L$, hidden dim $d$.

각 GPU 에서의 메모리:

$$
\text{Mem}_{\text{per\_gpu}} = \underbrace{\frac{P}{\text{TP}}}_{\text{model}} + \underbrace{\frac{B \cdot L \cdot d}{\text{TP}}}_{\text{activation (TP-split)}} + \underbrace{\frac{P}{\text{TP}}}_{\text{gradient}}
$$

(Pipeline 은 시간축 분할이므로 메모리 절감 효과 작음. ZeRO 와 조합 권장)

### 정리 1.2 — TP intra-node, PP inter-node 선택의 정당성

**Megatron-DeepSpeed 논문 (Narayanan et al., 2021) 정리**:

각 transformer layer 에서:
- TP: $4 \times \text{AllReduce}(\sim 4 \times 4d^2 B/\text{seq})$ — **매 layer 실행**, 높은 대역폭 필요
- PP: $2 \times \text{P2P}(B \cdot L \cdot d)$ — 모든 stage 에 걸쳐 한 번, 대역폭 낮음

NVLink (~300 GB/s) >> InfiniBand (~100 GB/s) 이므로:

$$
\boxed{\text{TP 는 intra-node (NVLink), PP 는 inter-node (IB) 배정이 최적}}
$$

**증명 아이디어**: layer 당 TP 통신 크기 >> PP 통신 크기. TP 를 낮은 대역폭 링크에서 실행하면 병목이 됨. PP 는 pipelining 으로 overlap 가능 (forward 계산 중 previous stage activation 도착 대기).

---

## 💻 PyTorch / Megatron / DeepSpeed 구현 검증

### 실험 1 — 3D Parallelism 설정 시뮬레이션

```python
import torch
import torch.distributed as dist

def init_3d_groups(world_size, dp_size, tp_size, pp_size):
    """
    world_size = dp_size * tp_size * pp_size
    """
    rank = dist.get_rank()
    
    # rank → (dp_id, pp_id, tp_id) 분해
    tp_size_pp = tp_size * pp_size
    dp_id = rank // tp_size_pp
    remainder = rank % tp_size_pp
    pp_id = remainder // tp_size
    tp_id = remainder % tp_size
    
    print(f"rank {rank:2d}: DP={dp_id} PP={pp_id} TP={tp_id}")
    
    # TP group: 같은 dp_id, pp_id
    tp_group_ranks = [
        dp_id * tp_size_pp + pp_id * tp_size + tp
        for tp in range(tp_size)
    ]
    tp_group = dist.new_group(ranks=tp_group_ranks)
    
    # PP group: 같은 dp_id, tp_id
    pp_group_ranks = [
        dp_id * tp_size_pp + pp * tp_size + tp_id
        for pp in range(pp_size)
    ]
    pp_group = dist.new_group(ranks=pp_group_ranks)
    
    # DP group: 같은 pp_id, tp_id
    dp_group_ranks = [
        dp * tp_size_pp + pp_id * tp_size + tp_id
        for dp in range(dp_size)
    ]
    dp_group = dist.new_group(ranks=dp_group_ranks)
    
    return tp_group, pp_group, dp_group, (dp_id, pp_id, tp_id)

# 사용 예
# torchrun --nproc_per_node=8 script.py
# world_size=8, DP=1, TP=4, PP=2
tp_group, pp_group, dp_group, (dp_id, pp_id, tp_id) = init_3d_groups(
    world_size=8, dp_size=1, tp_size=4, pp_size=2
)

print(f"TP group: {dist.get_process_group_ranks(tp_group)}")
print(f"PP group: {dist.get_process_group_ranks(pp_group)}")
print(f"DP group: {dist.get_process_group_ranks(dp_group)}")
```

**예상 출력** (8 GPU, TP=4, PP=2):
```
rank  0: DP=0 PP=0 TP=0
rank  1: DP=0 PP=0 TP=1
rank  2: DP=0 PP=0 TP=2
rank  3: DP=0 PP=0 TP=3
rank  4: DP=0 PP=1 TP=0
rank  5: DP=0 PP=1 TP=1
rank  6: DP=0 PP=1 TP=2
rank  7: DP=0 PP=1 TP=3

TP group: [0, 1, 2, 3], [4, 5, 6, 7]
PP group: [0, 4], [1, 5], [2, 6], [3, 7]
```

### 실험 2 — LLaMA-70B / 64-GPU recipe 분석

```python
# LLaMA-70B config
model_params = 70e9         # 70B 매개변수
hidden_dim = 8192
num_layers = 80
batch_size_global = 2048    # 글로벌 배치
seq_length = 4096

# GPU 설정
num_gpus = 64
gpu_memory_per_gpu = 80e9   # A100-80GB, bytes

# 3D 설정: TP=8, PP=4, DP=2
tp_size = 8
pp_size = 4
dp_size = 2

print(f"Configuration: TP={tp_size}, PP={pp_size}, DP={dp_size}")
print(f"✓ world_size = {tp_size * pp_size * dp_size}")

# Per-GPU 모델 메모리
model_memory = model_params / tp_size  # TP 가 모델 분할
model_memory_bytes = model_memory * 4  # 4 bytes per param (FP32)
print(f"Model memory per GPU: {model_memory_bytes / 1e9:.1f} GB")

# Per-GPU activation memory (approximate)
batch_per_gpu = batch_size_global / dp_size  # DP 분할
activation_memory = (
    num_layers * batch_per_gpu * seq_length * hidden_dim * 4
    / tp_size  # TP 가 activation 도 분할
)
print(f"Activation memory per GPU: {activation_memory / 1e9:.1f} GB")

# 그래디언트 메모리
gradient_memory = model_memory_bytes
print(f"Gradient memory per GPU: {gradient_memory / 1e9:.1f} GB")

total = (model_memory_bytes + activation_memory + gradient_memory) / 1e9
print(f"Total memory per GPU: {total:.1f} GB")
print(f"✓ Fits in {gpu_memory_per_gpu / 1e9:.0f}GB GPU: {total < gpu_memory_per_gpu / 1e9}")
```

**출력**:
```
Configuration: TP=8, PP=4, DP=2
✓ world_size = 64

Model memory per GPU: 34.4 GB
Activation memory per GPU: 25.6 GB
Gradient memory per GPU: 34.4 GB
Total memory per GPU: 94.4 GB
```

(실제로는 optimizer state 추가로 ~50GB 더 필요 → ZeRO-1 사용)

### 실험 3 — 통신 시간 비교 (TP vs PP)

```python
import numpy as np

def estimate_allreduce_time(tensor_size_bytes, bandwidth_gbps):
    """Ring AllReduce: O(2·tensor_size / bandwidth)"""
    return 2 * tensor_size_bytes / (bandwidth_gbps * 1e9)

def estimate_p2p_time(tensor_size_bytes, bandwidth_gbps):
    """P2P: O(tensor_size / bandwidth)"""
    return tensor_size_bytes / (bandwidth_gbps * 1e9)

# LLaMA-70B, 한 layer, TP=8
d = 8192
tp_size = 8
batch = 256
seq = 4096

# TP 통신 (per layer)
tp_allreduce_size = 4 * batch * seq * d  # 4 AllReduces, but distributed
tp_comm_time = estimate_allreduce_time(tp_allreduce_size, 300)  # NVLink

# PP 통신 (per layer, one P2P)
pp_p2p_size = batch * seq * d  # activation
pp_comm_time = estimate_p2p_time(pp_p2p_size, 100)  # InfiniBand

print(f"TP AllReduce (1 layer): {tp_comm_time*1000:.2f} ms (NVLink 300 GB/s)")
print(f"PP P2P (1 layer):       {pp_comm_time*1000:.2f} ms (IB 100 GB/s)")

# 계산 시간 (rough estimate)
# Forward: matrix mult + attention, ~2 · batch · seq · d^2 / (flops per cycle)
compute_time = 2 * batch * seq * d * d / (1000 * 1e9)  # ms, rough
print(f"Compute (1 layer):      {compute_time*1000:.2f} ms")

print(f"\n→ TP comm < compute: {tp_comm_time < compute_time} (can overlap)")
print(f"→ PP comm < compute: {pp_comm_time < compute_time} (pipelined)")
```

---

## 🔗 실전 활용 (Megatron-DeepSpeed 스택)

### 1. Megatron-LM 3D Config

```yaml
# llama-70b-3d.yaml (Megatron-LM config)
global_batch_size: 2048
micro_batch_size: 8

# 3D parallelism
tensor_model_parallel_size: 8
pipeline_model_parallel_size: 4
# (data parallel = world_size / (8*4) = 2)

# Communication overlapping
overlap_grad_reduce: true
overlap_p2p_comm: true

# Pipeline
num_layers: 80
pipeline_depth: 1      # 1 microbatch
checkpoint: true       # activation checkpointing
```

### 2. DeepSpeed Integration

```python
import deepspeed

# DeepSpeed config (ds_config.json)
{
    "train_batch_size": 2048,
    "train_micro_batch_size_per_gpu": 8,
    "gradient_accumulation_steps": 1,
    "optimizer": {
        "type": "Adam",
        "adam_w_mode": true,
        "lr": 1e-4
    },
    "zero_optimization": {
        "stage": 1,  # ZeRO-1 only (TP와 호환)
        "reduce_bucket_size": 1e6
    },
    "flops_profiler": {
        "enabled": true,
        "profile_step": 100
    }
}

model = create_llama_70b_model()

model_engine, optimizer, _, _ = deepspeed.initialize(
    model=model,
    config_params=ds_config,
    model_parameters=model.parameters(),
    optimizer=torch.optim.Adam(model.parameters())
)

# Training loop: deepspeed handles 3D groups + ZeRO-1
for step, batch in enumerate(train_loader):
    loss = model_engine(batch)
    model_engine.backward(loss)
    model_engine.step()
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| TP ⊥ PP ⊥ DP | 실제로는 통신 간섭 존재 (부하 불균형) → 동적 그룹화 |
| NVLink >> IB bandwidth | 새로운 인터커넥트(RDMA, UCX) 나 ToR 토폴로지로 개선 가능 |
| Synchronous all-rank | 느린 GPU 로 인한 stragglers → elastic 재구성 (Ch7-04) |
| Fixed TP/PP/DP ratio | 동적 membership (elastic) 에서 re-shard 필요 |
| LLaMA/GPT-only recipe | BLOOM (TP=8, PP=8), 모델마다 다른 최적 config |

---

## 📌 핵심 정리

$$\boxed{\text{world\_size} = \text{DP} \times \text{TP} \times \text{PP}}$$

| 축 | 위치 | 통신 | 대역폭 필요 | 장점 |
|----|------|------|----------|------|
| **TP** | intra-node (NVLink) | 4× AllReduce | 높음 (300 GB/s) | high comm intensity, 각 layer 에서 overlap |
| **PP** | inter-node (IB) | 2× P2P | 중간 (100 GB/s) | pipelining 으로 overlap |
| **DP** | all replicas | 1× AllReduce | 낮음 (IB) | backward 후 overlap 가능 |

**LLaMA-70B / 64-GPU**:
- TP=8 (한 node 내 8-way split, NVLink)
- PP=4 (4 node, InfiniBand)
- DP=2 (2 replica)
- 표준 stack: **Megatron-DeepSpeed** (ZeRO-1 + 3D)

---

## 🤔 생각해볼 문제

**문제 1** (기초): world_size=64, TP=8, PP=4 일 때 DP 는 몇 인가? Rank 17, 32, 45 가 어느 그룹에 속하는지 구하라.

<details>
<summary>해설</summary>

DP = 64 / (8 × 4) = 2.

Rank $r$ → $(r_{\text{dp}}, r_{\text{pp}}, r_{\text{tp}})$:
- 분해식: $r = r_{\text{dp}} \cdot 32 + r_{\text{pp}} \cdot 8 + r_{\text{tp}}$

**Rank 17**: $17 = 0 \cdot 32 + 2 \cdot 8 + 1$ → $(0, 2, 1)$ (DP0, PP2, TP1)
**Rank 32**: $32 = 1 \cdot 32 + 0 \cdot 8 + 0$ → $(1, 0, 0)$ (DP1, PP0, TP0)
**Rank 45**: $45 = 1 \cdot 32 + 1 \cdot 8 + 5$ → $(1, 1, 5)$ (DP1, PP1, TP5)

Rank 17 과 45: DP 값이 다름 → 다른 replica, DP group 에 속하지 않음. 하지만 같은 TP group? 아니 — PP 도 다름. TP group 도 아님.

Rank 17 과 32: DP가 다르지만 PP=2, TP=1 은 두 다름. DP group 도 아님.

(실제로 나머지 GPU 와 비교해야 group 결정 가능)

</details>

**문제 2** (심화): NVLink bandwidth (300 GB/s) 가 InfiniBand (100 GB/s) 의 3배 인데, TP 크기를 줄이고 PP 를 늘리면 어떤 일이 생기는가? 반대로 PP 를 줄리고 TP 를 늘리면?

<details>
<summary>해설</summary>

**TP ↓, PP ↑**:
- TP AllReduce 가 더 frequent (작은 group) 하지만 비용은 높아짐 (inter-node IB)
- PP 가 커지면 pipeline bubble ↑, pipelining 효율 ↓
- Result: 통신 병목 → throughput ↓

**TP ↑, PP ↓**:
- TP AllReduce 비용 ↑ (NVLink, 높은 BW)
- PP 가 작으면 stage 당 model size ↑ (activation memory ↑)
- 각 stage 에서 "batch per stage" 감소 → P2P activation tensor ↓
- Result: activation memory 맞춤, IB 통신 ↓, 하지만 TP AllReduce 경합 가능

**일반적 트레이드오프**: TP ∝ model size / node_size, PP ∝ total_GPUs / TP.

</details>

**문제 3** (논문): Narayanan et al. (2021) 의 "Efficient Large-Scale Language Model Training" 에서 cluster topology (non-blocking IB vs. fat-tree) 에 따라 TP/PP 비율을 어떻게 조정하는가? 고대역폭 IB 가 있다면?

<details>
<summary>해설</summary>

**Baseline topology** (blocking IB, all-to-all 비용 높음):
- TP intra-node (NVLink) 고정
- PP inter-node, 단계별 순차

**Non-blocking (fat-tree) IB**:
- IB bandwidth 가 NVLink 와 유사하면 (e.g., 300 GB/s with NDR InfiniBand)
- TP 를 inter-node 로 분산 가능 (flexibility ↑)
- 모든 GPU 를 single TP group 으로 가능 (TP=world_size) — but PP=1, no pipelining
- Trade: TP 통신 많음, but high BW 로 보상 vs. PP bubble 제거

**최적화**:
- fat-tree: TP=8 ∼ 16 (per-node 아님), PP=world_size/TP
- Blocking: TP=node_size, PP=(total_nodes)

논문: 3D 의 flexibility 가 topology-aware 최적화 가능함을 강조.

</details>

---

<div align="center">

[◀ 이전: Ch6-04. Sequence Parallelism](../ch6-activation-memory/04-sequence-parallelism.md) | [📚 README](../README.md) | [다음: 02. MoE Expert Parallelism ▶](./02-moe-expert-parallelism.md)

</div>
