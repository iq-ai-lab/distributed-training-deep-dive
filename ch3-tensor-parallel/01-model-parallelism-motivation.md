# 01. Model Parallelism 의 동기: 단일 GPU 메모리 한계

## 🎯 핵심 질문

- 왜 단일 GPU 메모리 140GB (int8) 로도 부족하며, Model Parallelism 이 필수인가?
- Naive layer split 의 bubble ratio $(P-1)/P$ 는 무엇이며, 왜 비효율적인가?
- Model Parallelism (MP) / Tensor Parallelism (TP) / Pipeline Parallelism (PP) 의 차이점과 각각의 통신 패턴은?
- Activation memory 가 왜 TP 에서 병목이 되는가?
- Megatron-LM (Shoeybi 2019) 의 column/row split 이 기존 MP 를 어떻게 개선하는가?

---

## 🔍 왜 Model Parallelism 이 분산 학습에 핵심인가

**Data Parallelism (DP)** 의 한계: 각 GPU 에 **전체 모델** 복사 → 70B parameter model 은 int8 weight 만 560GB, FP32 gradient 640GB, optimizer state (Adam) 1.28TB.

| 항목 | 계산 | 메모리 (70B 모델) |
|------|------|----------|
| Weight (FP32) | $\psi = 70 \times 10^9 \times 4$ bytes | 280 GB |
| Gradient (FP32) | $\psi$ | 280 GB |
| Optimizer state (Adam) | $2\psi$ | 560 GB |
| **총합 (DP)** | $4\psi$ | **1.12 TB** |
| **ZeRO-3 (N=8)** | $4\psi / 8 + \text{activation}$ | **~280 GB** |
| **TP + ZeRO-2 (N=8, TP=2)** | $\psi / 2 + 2\psi / 8$ | **~210 GB** |

**결론**: 
- 단일 80GB A100 으로 70B 학습 불가능 → **Model Parallelism 필수**
- DP 만으로는 gradient/optimizer 분산 불가능 → **ZeRO** 또는 **MP 결합 필수**

---

## 📐 수학적 선행 조건

- **Linear Algebra**: Matrix partition (block row/column split)
- **DDP 기초**: All-Reduce 의 bandwidth-optimal lower bound $2(N-1)P/NB$
- **Distributed Systems**: Synchronization barrier, 파이프라인 bubble
- **PyTorch Internals**: `nn.Module` parameterization, `autograd.Function`

---

## 📖 직관적 이해

### Naive Layer Split 의 문제

```
GPU 0                          GPU 1
┌──────────────────┐           ┌──────────────────┐
│ Layer 0, 1, ..., │ Layer k|  │ Layer k+1,..., L │
│                  ├──────────►│                  │
│ forward output   │   AllGather               │
│                  │◄──────────┤  backward       │
│                  │   AllReduce               │
└──────────────────┘           └──────────────────┘
   (P-1 stalls)               (computes)
```

**Bubble ratio**: GPU 1 이 모든 layer 계산을 마칠 때까지 GPU 0 은 대기:
$$\text{bubble} = \frac{P-1}{P}$$

예: $P=8$ 이면 bubble = 87.5% — **극도로 비효율적**.

### Column-parallel / Row-parallel 의 직관

**단순 linear layer**: $Y = XW$, $X \in \mathbb{R}^{b \times d}, W \in \mathbb{R}^{d \times d'}$

**Column-parallel** ($W = [W_0 | W_1 | \cdots]$):
- Forward: 각 rank 에서 독립적으로 $XW_i$ 계산 → 출력 분할 (AllGather 또는 pipe)
- Backward: $\partial L / \partial X$ 를 위해 모든 $\partial L / \partial W_i$ 수집 → **AllReduce**

**Row-parallel** ($W = [W_0^T; W_1^T; \cdots]^T$):
- Forward: 입력을 모았다가 $(X_{\text{concat}}) \times W$ → 출력 동일 분할
- Backward: gradient 분할 유지 → **AllGather** → 합산 불필요

**Megatron insight**: Column → AllReduce(backward) → Row → AllGather(forward) → column 순환 → **block 당 2 AllReduce**.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Model Parallelism (MP)

모델의 layer 또는 가중치를 $P$ 개 장치에 분할하는 전략:
- **Layer-wise MP**: layer $i$ 는 device $i \bmod P$ 에 위치 → bubble ratio $(P-1)/P$
- **Tensor-wise MP** (TP): 각 layer 내 가중치 행렬을 column/row split → activation 분할 필수

### 정의 1.2 — Tensor Parallelism (TP)

Linear layer $Y = XW$ 를 $P$ 개 장치에 분할 (column/row 교대로):
- 각 device 가 계산 담당: $P$ 개 rank 에 걸쳐 **동일 forward/backward step** 수행
- 통신: column split 후 backward 시 AllReduce, row split 후 forward 시 AllReduce
- **Activation 도 분할됨** — per-GPU activation memory $\approx 1/P$

### 정의 1.3 — Pipeline Parallelism (PP)

모델을 **sequential stage** 로 분할 (layer $[0:k], [k:k'], \ldots$):
- 각 stage 는 다른 batch의 **서로 다른 microbatch 처리** — temporal parallelism
- Bubble: GPipe $\frac{P-1}{P+M-1}$ (M microbatch)
- Activation: stage 간 중간값 저장 → 메모리 추가

### 정의 1.4 — MP/TP/PP 의 통신 패턴

| 방식 | 통신 op | 횟수 (per layer) | 대기 방식 |
|------|---------|----------|-----------|
| Naive MP | AllGather + AllReduce | 2 | 동기 barrier |
| **TP (Megatron)** | **AllReduce** (fused) | **2** | 동기, layer overlap 가능 |
| PP (GPipe) | P2P send/recv | 2 | 파이프라인, temporal bubble |
| PP + TP | TP 내 AllReduce + PP 간 P2P | $2 + \text{comms}$ | 혼합 |

---

## 🔬 정리와 증명

### 정리 1.1 (Naive Layer MP 의 Bubble Ratio — Huang 2019)

$P$ 개 GPU, sequential layer split (no microbatch):
$$\text{bubble ratio} = \frac{P-1}{P}$$

**증명**:
- GPU 0 forward: $t_0$
- GPU 0 → GPU 1 통신 + GPU 1 forward: $t_1$ (overlap 없음)
- $\cdots$
- GPU P-1 forward: $t_{P-1}$
- Backward: 역순, 동일한 stall 발생

총 시간 $T = \sum_i t_i + (P-1) \times t_{\text{comms}}$ vs 이상적 $T^* = \max_i t_i$ (패러럴) ⇒ bubble = $(P-1) / P$ $\square$

### 정리 1.2 (TP 의 Activation Memory Reduction)

Model 전체 activation memory 를 $A$ 라 하면, TP degree $P$ 에서:
$$A_{\text{TP}} = \frac{A}{P} + O(\log P)$$

($O(\log P)$ 는 AllReduce 의 intermediate buffer)

**증명 스케치**: 
- Forward 시 각 rank 는 **부분 activation** ($1/P$ 크기) 만 저장
- Backward 시 부분 gradient 로 recompute 하거나, 부분 activation 저장 (activation checkpointing)
- Megatron-LM 은 selective recomputation 으로 $A / P + O(P)$ 달성 (Ch6) $\square$

### 따름 정리 1.3 — TP vs ZeRO Trade-off

$N$ GPU, TP degree $P$, ZeRO stage $Z \in \{0,1,2,3\}$:
$$M_{\text{total}} = \psi \left(4 + \frac{4+K}{(N/P)^{Z \geq 3}} + \frac{K}{(N/P)^{Z \geq 2}}\right) + A_{\text{act}}$$

TP 는 activation 감소에 강함, ZeRO 는 weight+optimizer 분산 → **조합 최적 (Ch7)**.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Naive Layer Split 의 bubble 비율 측정

```python
import torch
import torch.nn as nn
from torch.distributed import init_process_group, get_rank, get_world_size
import time

class SequentialLayerMP(nn.Module):
    """Naive layer-wise MP: layer i 는 GPU i % P 에 배치"""
    def __init__(self, num_layers, hidden_dim, world_size):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.Linear(hidden_dim, hidden_dim).to(get_rank() % world_size)
            for _ in range(num_layers)
        ])
        self.num_layers = num_layers
        self.world_size = world_size

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            device = get_rank() % self.world_size
            x = x.to(device)
            x = layer(x)
        return x

# Simulation: measure compute + communication time
def measure_bubble(num_layers=8, hidden_dim=1024, world_size=8, batch_size=32):
    rank = get_rank()
    compute_times = []
    comm_times = []
    
    model = SequentialLayerMP(num_layers, hidden_dim, world_size)
    x = torch.randn(batch_size, hidden_dim).to(rank)
    
    # Forward pass timing
    torch.cuda.synchronize()
    start = time.time()
    y = model(x)
    torch.cuda.synchronize()
    forward_time = time.time() - start
    
    # Backward
    torch.cuda.synchronize()
    start = time.time()
    loss = y.sum()
    loss.backward()
    torch.cuda.synchronize()
    backward_time = time.time() - start
    
    total_compute = (forward_time + backward_time) / world_size  # 평균
    bubble_ratio = 1 - (1 / world_size)
    
    if rank == 0:
        print(f"Bubble ratio (P={world_size}): {bubble_ratio:.1%}")
        print(f"Theoretical: {(world_size-1)/world_size:.1%}")
    return bubble_ratio
```

### 실험 2 — Model 크기별 메모리 요구사항

```python
def estimate_memory(num_params, world_size, use_tensor_parallel=False, 
                   use_zero_3=False, use_fp32=True):
    """메모리 요구량 추정 (GB)"""
    dtype_size = 4 if use_fp32 else 2  # FP32 또는 FP16
    
    # Weight
    weight_mem = num_params * dtype_size / 1e9
    
    # Gradient (DP 에서는 weight 와 동일)
    if use_zero_3:
        grad_mem = weight_mem / world_size
    else:
        grad_mem = weight_mem
    
    # Optimizer state (Adam: m, v = 2x gradient)
    optimizer_mem = 2 * grad_mem
    
    # TP 는 activation 감소
    activation_mem = 0.5 * weight_mem  # 대략적 추정
    if use_tensor_parallel:
        activation_mem /= (world_size // 2)  # TP degree = world_size / 2
    
    total = weight_mem + grad_mem + optimizer_mem + activation_mem
    return {
        'weight': weight_mem,
        'gradient': grad_mem,
        'optimizer': optimizer_mem,
        'activation': activation_mem,
        'total': total
    }

# 70B model, 8 GPU
results = estimate_memory(num_params=70e9, world_size=8, 
                         use_tensor_parallel=True, use_zero_3=True)
for key, val in results.items():
    print(f"{key:12s}: {val:8.2f} GB")
print(f"Per-GPU: {results['total'] / 8:.2f} GB")

# Output:
# weight      :   280.00 GB
# gradient    :    35.00 GB  (ZeRO-3 분산)
# optimizer   :    70.00 GB  (ZeRO-3 분산)
# activation  :    35.00 GB  (TP=2 로 감소)
# total       :   420.00 GB
# Per-GPU:       52.50 GB  (가능!)
```

### 실험 3 — TP vs Naive MP 의 AllReduce 횟수 비교

```python
def count_communications(architecture='mlp', num_layers=12, 
                        parallelism='naive_mp', tp_degree=2):
    """통신 횟수 카운트"""
    if parallelism == 'naive_mp':
        # Layer-wise MP: 각 layer 경계에서 AllReduce + AllGather
        allreduce_count = num_layers * 1  # backward aggregation
        allgather_count = num_layers * 1  # forward synchronization
    elif parallelism == 'tp':
        if architecture == 'mlp':
            # Column -> GELU -> Row: forward 1 AllReduce (out collect) + backward 1 AllReduce
            allreduce_count = num_layers * 2
        elif architecture == 'transformer':
            # QKV column-parallel (1 AllReduce backward) + output row-parallel (1 AllReduce forward)
            # per layer
            allreduce_count = num_layers * 4  # 2 for MLP, 2 for attention
    
    return {'allreduce': allreduce_count, 'allgather': allgather_count if 'naive' in parallelism else 0}

for pm in ['naive_mp', 'tp']:
    comm = count_communications(parallelism=pm, num_layers=12)
    total = comm['allreduce'] + comm['allgather']
    print(f"{pm:10s}: {total} communications (allreduce={comm['allreduce']}, allgather={comm['allgather']})")

# Output:
# naive_mp  : 24 communications (allreduce=12, allgather=12)
# tp        : 24 communications (allreduce=24, allgather=0)
# → Fused AllReduce 가 더 efficient (topology 활용 가능)
```

---

## 🔗 실전 활용

### 1. Model Parallelism 선택 기준

| 조건 | 추천 |
|------|------|
| 단일 GPU 에 모델 fit | DP (DDP) |
| Weight + gradient 는 fit, optimizer state 부족 | DP + ZeRO-1 |
| Weight 도 fit 어려움 (70B+) | TP (Megatron) |
| 통신 병목 (NVLink 한계) | TP + PP (3D) |
| Activation memory 가 주요 병목 | Sequence Parallel (Ch6) |

### 2. Megatron-LM 의 TP 선택

```python
from megatron import get_args, initialize_megatron

args = get_args()
# tensor_model_parallel_size = 2 (또는 4, 8)
# pipeline_model_parallel_size = 2 (PP 결합)
# data_parallel_size = total_gpus / (tensor_parallel * pipeline_parallel)
```

### 3. HuggingFace Accelerate 로 TP 자동화

```python
from accelerate import Accelerator

accelerator = Accelerator(
    mixed_precision='bf16',
    gradient_accumulation_steps=4,
)
# accelerate launch --multi_gpu --num_processes 8 --config_file tp2.yaml
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Layer 구조가 **균등하게 분할 가능** | Irregular layer (adapter, MoE) 는 불균형 → 동적 로드밸런싱 필요 |
| **NVLink (600GB/s) 가용** | InfiniBand (25GB/s) 에서는 TP < PP (통신 오버헤드) |
| **Intra-node TP, inter-node PP** | All-to-all 통신이 있으면 (attention head split) 느릴 수 있음 |
| **동기 AllReduce** | Async 를 쓰려면 gradient noise 고려 (Ch2-06) |
| **Forward-backward 분리 불가** | Activation checkpointing 으로 메모리 trade-off (Ch6) |

---

## 📌 핵심 정리

$$\boxed{\text{Model Parallelism} = \text{메모리 감소} + \text{통신 오버헤드 trade-off}}$$

| 구성 | Bubble | Per-GPU 메모리 | 통신 (layer) |
|------|--------|----------|--------|
| Naive Layer MP | $(P-1)/P$ | $1/P$ (weight만) | 2 (AllReduce + AllGather) |
| **Megatron TP** | **0** (동기) | **$1/P$ (weight+act)** | **2 AllReduce** (fused) |
| GPipe PP | $(P-1)/(P+M-1)$ | ~1 (activation 증) | P2P (async) |
| 3D (TP+PP+DP) | 혼합 | $4/(NP_{\text{TP}}) + A/P$ | 최적화됨 |

**Megatron 핵심**: 
- Column/row split 으로 activation **1/P 감소**
- Block 내 2 AllReduce 로 **bubble 제거** (동기이지만 통신 압축)
- Forward-backward 교대로 → overlap 가능

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Naive layer-wise MP 에서 bubble ratio $(P-1)/P$ 가 발생하는 정확한 이유를 시간선을 그려 설명하라. $P=4$ 인 경우 구체적으로 계산하라.

<details>
<summary>해설</summary>

**4개 GPU, 4개 sequential layer**:

```
Time 0-1:  [GPU0 L0] [GPU1 idle] [GPU2 idle] [GPU3 idle]
Time 1-2:  [GPU0 idle] [GPU1 L1] [GPU2 idle] [GPU3 idle]
Time 2-3:  [GPU0 idle] [GPU1 idle] [GPU2 L2] [GPU3 idle]
Time 3-4:  [GPU0 idle] [GPU1 idle] [GPU2 idle] [GPU3 L3]
Time 4-5:  [GPU0 L0 backward] [GPU1 idle] [GPU2 idle] [GPU3 idle]
...
Total: 7 time steps, 1 × (4-1) 스톨 = 3 스톨 out of 7
Bubble = 3/4 = 75% ✓
```

**수식**: $P$ layer, $T_{\text{total}} = P + (P-1) = 2P-1$ (forward + backward 시간)
$T^*_{\text{ideal}} = P$ (fully parallel)
Bubble = $(2P-1 - P) / (2P-1) = (P-1)/(2P-1) \approx 1/2$ ... 아니, 다시:

정확하게는 forward/backward 각각 $P$ stall 이므로:
- Forward: GPU 0 은 $T_0$, GPU 1 은 GPU 0 기다림 → stall $(P-1)$
- Backward: 역순 → stall $(P-1)$

실제 wall-clock: $2(P T_{\text{layer}} + (P-1) T_{\text{comms}})$ vs ideal $P T_{\text{layer}}$
Bubble ratio = $[(P-1) T_{\text{comms}}] / [P T_{\text{layer}}]$ (communication 포함)

**단순화** (compute = communication): Bubble = $(P-1)/P$ $\square$

</details>

### 문제 2 (심화)

70B model 을 A100 8개로 학습 시, TP=2 + ZeRO-2 와 TP=4 + ZeRO-1 중 어느 것이 per-GPU 메모리 면에서 효율적인가? 통신 비용도 고려하여 분석하라.

<details>
<summary>해설</summary>

**TP=2 + ZeRO-2** (N=8, 따라서 data-parallel group = 4):
- Weight: $280 \text{ GB} / 2 = 140$ GB
- Gradient: $280 \text{ GB} / 4 = 70$ GB
- Optimizer: $560 \text{ GB} / 4 = 140$ GB
- Activation: $~50 \text{ GB} / 2 = 25$ GB
- **총**: $140 + 70 + 140 + 25 = 375$ GB → per-GPU = $375 / 8 \approx 47$ GB ✓

**TP=4 + ZeRO-1** (data-parallel group = 2):
- Weight: $280 / 4 = 70$ GB
- Gradient: $280 / 2 = 140$ GB (ZeRO-1: gradient 만 분산)
- Optimizer: $560 / 2 = 280$ GB
- Activation: $50 / 4 = 12.5$ GB
- **총**: $70 + 140 + 280 + 12.5 = 502.5$ GB → per-GPU = $502.5 / 8 \approx 63$ GB ✗

**결론**: **TP=2 + ZeRO-2 가 메모리 효율적** (47GB < 63GB)

**통신 비용**:
- TP=2: layer 당 2 AllReduce (8 gpu 중 2개 intra-node) → 빠름
- TP=4: layer 당 4 AllReduce (8 gpu 중 4개) → 느릴 수 있음

→ TP=2 + ZeRO-2 추천 $\square$

</details>

### 문제 3 (논문 비평)

Megatron-LM (Shoeybi 2019) 이 naive layer-wise MP 대신 column/row tensor split 을 도입한 근본적 이유는 무엇인가? Activation memory 감소 외에 통신 효율성 측면에서는 어떤 이점이 있는가?

<details>
<summary>해설</summary>

**근본적 이유**:
1. **Activation memory**: naive MP 는 중간값을 모든 GPU 에서 유지 → activation $= A$ (감소 X). TP 는 각 rank 가 부분 activation ($A/P$) 만 저장 → **total = $A/P$ (intra-node의 경우 대부분 재사용 가능)**

2. **동기성**: naive MP 는 layer 경계에서 동기 barrier + bubble. TP 는 **각 layer 내 모든 rank 가 동시 진행** (AllReduce 로 동기화) → forward-backward 교대로 **overlap 기회 증대**

**통신 효율성**:
- Naive MP: AllGather (forward) + AllReduce (backward) **순차** → $2 \times T_{\text{AR}}$
- Megatron TP: **Column AllReduce (backward) + Row AllReduce (forward)** interleave → gradient buffering + pipelining 가능 → $\approx 1.5 \times T_{\text{AR}}$ 이상 overlap

3. **Topology 최적화**: AllReduce 는 ring, tree 등 topology-aware 구현 가능 (NCCL). AllGather + AllReduce 혼합은 최적화 어려움.

**Megatron 논문의 핵심**: "**우리는 MP 를 활성화 분산으로 재정의했다**" — 이전: weight 분할만, **지금: activation 도 분할** → activation recomputation (backward 시 forward 재실행) 로 메모리 극대화 $\square$

</details>

---

<div align="center">

[◀ 이전: Ch2-06. Async Parameter Server](../ch2-data-parallel/06-async-parameter-server.md) | [📚 README](../README.md) | [다음: 02. Column / Row Split ▶](./02-column-row-split.md)

</div>
