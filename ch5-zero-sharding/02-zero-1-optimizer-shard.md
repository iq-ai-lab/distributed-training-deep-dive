# 02. ZeRO-1 — Optimizer State Sharding

## 🎯 핵심 질문

- ZeRO-1 에서 optimizer state (master, m, v) 를 N 등분할 때, per-GPU 메모리는 정확히 얼마인가?
- Gradient 는 왜 reduction 해야 하는가? AllGather 와 ReduceScatter 의 차이는?
- Per-rank optimizer state K ψ/N 은 어떻게 updated parameters 를 broadcast 할까?
- ZeRO-0 (baseline 16ψ) 에서 ZeRO-1 (4ψ + Kψ/N) 로 가며 어떤 통신 패턴이 추가되는가?

---

## 🔍 왜 Optimizer State Sharding 이 첫 번째 타겟인가

Chapter 01 의 분석:
- 70B DDP: 1120 GB per-GPU ← **불가능**
- 70B ZeRO-0 (no shard): 여전히 1120 GB

**Key observation**: Optimizer state (K=12ψ) 이 **가장 큰 단일 component** (12/16 = 75%):
- FP32 master: 4ψ
- m state: 4ψ
- v state: 4ψ

→ K ψ 를 N 등분하면 K ψ/N, per-GPU 메모리 **급격히 감소**.

**ZeRO-1 이득**: K ψ 에서 K ψ/N 으로 축소 — 12ψ 에서 12ψ/16 = 0.75ψ 로 (70B 모델에서 12 GB 감소).

---

## 📐 수학적 선행 조건

- **Ch1-02 (Ring AllReduce)**: 2-phase scatter-reduce + all-gather
- **Ch2-01 (DDP 기초)**: AllReduce 의 모든 rank 에서 동일한 결과
- **Ch5-01**: Per-rank 메모리 분해 (16ψ = 2+2+K)
- **Communication**: rank-to-rank 동기, gradient buffer management

---

## 📖 직관적 이해

### Optimizer State 분산의 아이디어

```
ZeRO-0 (모든 rank 에서 full state):
GPU 0: [m_0~3 | v_0~3 | master_0~3]   (K=12ψ)
GPU 1: [m_0~3 | v_0~3 | master_0~3]   (K=12ψ, 중복!)
GPU 2: [m_0~3 | v_0~3 | master_0~3]   (K=12ψ, 중복!)
GPU 3: [m_0~3 | v_0~3 | master_0~3]   (K=12ψ, 중복!)
     ─────────────────────────────────
     Total replica: 4 × K ψ (낭비!)

ZeRO-1 (각 rank 이 K ψ/N 만 소유):
GPU 0: [m_0 | v_0 | master_0]         (K ψ / 4)
GPU 1: [m_1 | v_1 | master_1]         (K ψ / 4)
GPU 2: [m_2 | v_2 | master_2]         (K ψ / 4)
GPU 3: [m_3 | v_3 | master_3]         (K ψ / 4)
     ─────────────────────────────────
     Sharded: K ψ (각각 1/4 소유)
```

### 그림: ZeRO-1 의 통신 흐름

```
Step 1: Local gradient computation (모두 동일)
  GPU 0,1,2,3: ∂L/∂θ_0, ∂L/∂θ_1, ∂L/∂θ_2, ∂L/∂θ_3 (FP16)

Step 2: AllReduce gradients (parameter 별로 summation)
  GPU 0: ∂L/∂θ_0 += ∂L/∂θ_0|GPU1 + ∂L/∂θ_0|GPU2 + ∂L/∂θ_0|GPU3
  ...
  (모든 rank 에서 모든 ∂L/∂θ_i 가 summed)

Step 3: Local optimizer step (rank 별로 담당 partition)
  GPU 0: Adam(m_0, v_0, master_0) ← ∂L/∂θ_0 사용
  GPU 1: Adam(m_1, v_1, master_1) ← ∂L/∂θ_1 사용
  GPU 2: Adam(m_2, v_2, master_2) ← ∂L/∂θ_2 사용
  GPU 3: Adam(m_3, v_3, master_3) ← ∂L/∂θ_3 사용

Step 4: AllGather updated parameters (모든 GPU 가 전체 master weight 필요)
  GPU 0: AllGather [master_0, master_1, master_2, master_3] 
  GPU 1: AllGather [master_0, master_1, master_2, master_3]
  ...
  (비용: 2(N-1)P/N bytes = ~2P for large N)
```

### 메모리 레이아웃 ASCII

```
Forward 시작 전 (Parameter AllGather 후):
┌────────────────────────────────────────────────┐
│  GPU 0 메모리                                    │
├────────────────────────────────────────────────┤
│ [Params (FP16)]        : [θ_0|θ_1|θ_2|θ_3]   │ ← AllGather 결과
│ [Gradients (FP16)]     : [∂L/∂θ_0|...|∂L/∂θ_3] │
│ [Optimizer State (K)]   : [m_0|v_0|master_0]  │ ← sharded (GPU0 담당)
└────────────────────────────────────────────────┘
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Partition Index

$\theta = [\theta_0, \theta_1, \ldots, \theta_{N-1}]$ : N 개의 equal-sized partition (각 크기 ψ/N).

**Rank $i$ 가 소유한 optimizer state**:
$$
\text{rank } i \text{ owns: } m_i, v_i, \theta^{(opt)}_i \quad (\text{master weight})
$$

각 component 의 크기:
- $m_i \in \mathbb{R}^{\psi/N}$ (FP32), 4ψ/N bytes
- $v_i \in \mathbb{R}^{\psi/N}$ (FP32), 4ψ/N bytes
- $\theta^{(opt)}_i \in \mathbb{R}^{\psi/N}$ (FP32), 4ψ/N bytes

**Total per rank**: $K\psi/N$ bytes (K=12).

### 정의 2.2 — AllGather 와 ReduceScatter

**AllGather**: 모든 rank 가 같은 데이터를 받음.
$$
\text{AllGather}([x_0, x_1, \ldots, x_{N-1}]) \to \text{all receive } [x_0 \mid x_1 \mid \ldots \mid x_{N-1}]
$$
비용: $2(N-1)P/N$ bytes per rank (ring 기준).

**ReduceScatter**: 각 rank 가 자신의 partition 만 받음 (합산).
$$
\text{ReduceScatter}([y_0, y_1, \ldots, y_{N-1}]) \to \text{rank } i \text{ receives } \sum_j y_j[i]
$$
비용: 동일 $2(N-1)P/N$ bytes.

### 정의 2.3 — ZeRO-1 Step

**Input**: 모든 rank 에서 FP16 parameters $\theta_\text{FP16}$ (full, AllGather 로부터).

**Step 1 — Forward + Backward**: 로컬 gradient 계산, $g_i = \partial L / \partial \theta_i$ (FP16).

**Step 2 — AllReduce Gradients**: Ring AllReduce 로 모든 gradient summing.
$$
\bar{g}_i = \text{AllReduce}(g_i)
$$
각 rank 의 $i$ 번째 partition 에 대한 summed gradient.

**Step 3 — Local Optimizer Step**: Rank $i$ 가 자신의 partition 만 update.
$$
m_{i,t} = \beta_1 m_{i,t-1} + (1-\beta_1) \bar{g}_{i,t}
$$
$$
v_{i,t} = \beta_2 v_{i,t-1} + (1-\beta_2) \bar{g}_{i,t}^2
$$
$$
\theta^{(opt)}_{i,t+1} = \theta^{(opt)}_{i,t} - \eta \frac{m_{i,t}}{\sqrt{v_{i,t}} + \epsilon}
$$

**Step 4 — AllGather Updated Parameters**: 다음 forward 를 위해 전체 model replica 필요.
$$
\theta_\text{FP16} \leftarrow \text{AllGather}([\theta^{(opt)}_{0}, \theta^{(opt)}_{1}, \ldots])
$$
cast to FP16.

---

## 🔬 정리와 증명

### 정리 2.1 — ZeRO-1 Per-Rank Memory Formula

$$
\boxed{M_{\text{ZeRO-1}} = \underbrace{2\psi}_{\text{FP16 param}} + \underbrace{2\psi}_{\text{FP16 grad}} + \underbrace{K\psi/N}_{\text{opt state sharded}}}
$$

**증명**:

FP16 parameters 와 gradients 는 **모든 단계에서 full replica** 필요:
- Forward: $\theta_\text{FP16}$ (전체 사본)
- Backward: gradient accumulation (전체 단계)

따라서:
- Params: 2ψ bytes ✓
- Grads: 2ψ bytes ✓

Optimizer state 는 **sharded**:
- Master, m, v 각각 K/3 = 4ψ/3 크기
- Rank $i$ 는 자신의 partition 만: $(K/3 + K/3 + K/3) \times \psi/N = K\psi/N$ ✓

**Total**: $(2 + 2)ψ + K\psi/N = 4\psi + K\psi/N$ $\square$.

### 정리 2.2 — 통신 코스트

**Per training step 의 통신**:

1. **AllReduce Gradients** (ring):
   - Phase 1 (scatter-reduce): $(N-1) \times \frac{2\psi}{N}$ bytes
   - Phase 2 (all-gather): $(N-1) \times \frac{2\psi}{N}$ bytes
   - **Total**: $2(N-1) \times \frac{2\psi}{N} = \frac{4(N-1)\psi}{N} \approx 4\psi$ bytes

2. **AllGather Parameters** (ring):
   - Scatter-reduce phase 없음 (단순 broadcast 형태)
   - **Total**: $2(N-1) \times \frac{2\psi}{N} = \frac{4(N-1)\psi}{N} \approx 4\psi$ bytes

**총 통신**: $\approx 8\psi$ bytes per step (large N).

DDP (AllReduce params only) 대비: **2배 통신** (AllReduce gradients + AllGather params).

### 정리 2.3 — Memory Reduction vs Communication Trade-off

**ZeRO-0 → ZeRO-1 변화**:

| 항목 | ZeRO-0 | ZeRO-1 | 변화 |
|------|--------|--------|------|
| Per-GPU memory | $16\psi$ | $4\psi + K\psi/N$ | 감소 (K/N 에 의존) |
| AllReduce (gradients) | 1회 (param cast) | 명시적 1회 | 동일 |
| AllGather (parameters) | 0회 | 1회 | +1회 통신 |
| 계산 overhead | 0 | 0 | 동일 |

**70B, N=16 예시**:
- Memory: $16 \times 70 = 1120$ GB → $4 \times 70 + 12 \times 70 / 16 = 280 + 52.5 = 332.5$ GB (약 **71% 감소**)
- 통신: AllGather params (2P bytes) 추가

$\square$.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — ZeRO-1 메모리 계산

```python
import numpy as np

def zero1_memory(params_b, dp_degree):
    """
    ZeRO-1 per-rank 메모리.
    2ψ (FP16 params) + 2ψ (FP16 grads) + Kψ/N (opt sharded)
    K = 12
    """
    K = 12
    psi = params_b
    N = dp_degree
    
    param_grad = (2 + 2) * psi  # FP16 params + grads
    opt_sharded = K * psi / N   # optimizer state sharded
    
    return param_grad + opt_sharded

# 테이블
print("ZeRO-1 per-GPU memory (GB)")
print("=" * 70)
print(f"{'Model':>10}  {'DP':>4}  {'Params+Grads':>15}  {'Opt Sharded':>12}  {'Total':>10}")
print("-" * 70)

models = [(7, 8), (13, 16), (70, 16), (175, 64)]
for psi, N in models:
    pg = (2 + 2) * psi
    opt = 12 * psi / N
    total = pg + opt
    print(f"{psi:>5}B    {N:>3}    {pg:>8.1f} GB       {opt:>8.1f} GB    {total:>8.1f} GB")

# 예상:
#     Model   DP  Params+Grads  Opt Sharded  Total
# ───────────────────────────────────────────────
#     7B      8     28.0 GB        10.5 GB    38.5 GB
#    13B     16     52.0 GB        9.75 GB    61.75 GB
#    70B     16    280.0 GB       52.5 GB    332.5 GB
#   175B     64    700.0 GB       32.8 GB    732.8 GB
```

### 실험 2 — AllReduce + AllGather 통신량

```python
def zero1_communication_bytes(params_b, dp_degree):
    """
    Per-step communication for ZeRO-1.
    AllReduce gradients: 4(N-1)P/N bytes (ring)
    AllGather parameters: 2(N-1)P/N bytes (ring, simplified)
    Total: 4(N-1)P/N + 2(N-1)P/N = 6(N-1)P/N
    """
    P = params_b * 1e9 * 2  # in bytes (FP16)
    N = dp_degree
    
    # Ring AllReduce (2 phase, each P/N bytes)
    allreduce_bytes = 2 * (N - 1) * P / N * 2  # ×2 for forward+backward
    
    # Ring AllGather
    allgather_bytes = 2 * (N - 1) * P / N
    
    return allreduce_bytes, allgather_bytes

print("\nZeRO-1 Communication per step (GB)")
print("=" * 80)
print(f"{'Model':>10}  {'DP':>4}  {'AllReduce(2x)':>15}  {'AllGather':>15}  {'Total':>10}")
print("-" * 80)

for psi, N in models:
    P = psi * 1e9 * 2  # bytes
    allreduce = 2 * (N - 1) * P / N * 2 / 1e9
    allgather = 2 * (N - 1) * P / N / 1e9
    total = allreduce + allgather
    print(f"{psi:>5}B    {N:>3}    {allreduce:>8.1f} GB        {allgather:>8.1f} GB    {total:>8.1f} GB")
```

### 실험 3 — 시뮬레이션: Gradient AllReduce

```python
def simulate_allreduce_ring(param_shards, N):
    """
    Ring AllReduce 시뮬레이션.
    param_shards: list of N arrays, each shape (P/N,)
    returns: summed param_shards on all ranks
    """
    P = sum(len(s) for s in param_shards)
    summed = [np.zeros_like(s) for s in param_shards]
    
    # Scatter-reduce phase
    for step in range(N - 1):
        for rank in range(N):
            src_idx = (rank - step - 1) % N
            dst_idx = (rank - step) % N
            # Rank 는 src_idx 에서 받고, dst_idx 로 보냄
            summed[rank] += param_shards[src_idx]
            # (simplified: actual ring 은 더 복잡한 indexing)
    
    # All-gather phase
    for step in range(N - 1):
        for rank in range(N):
            src_idx = (rank - step) % N
            # Rank 는 src_idx 로부터 받음
            pass
    
    return summed

# 간단한 예시: 4-way partition
np.random.seed(42)
N = 4
param_shards = [np.random.randn(100) for _ in range(N)]

# AllReduce
print(f"\nRing AllReduce simulation (N={N} ranks):")
print(f"Shard 0 before: sum={param_shards[0].sum():.4f}")
expected_sum = sum(s.sum() for s in param_shards)
print(f"Expected global sum: {expected_sum:.4f}")
print(f"After AllReduce, each rank should have same {expected_sum:.4f} (all shards summed)")
```

### 실험 4 — PyTorch FSDP 과의 비교 (미리보기)

```python
# ZeRO-1 과 PyTorch FSDP 의 메모리 차이
# (FSDP 는 Ch5-05 에서 자세히)

def compare_zero1_vs_fsdp():
    """
    ZeRO-1: 4ψ + Kψ/N
    FSDP (ZeRO-3 동등): (4+K)ψ/N
    """
    psi, N = 70, 16
    K = 12
    
    zero1 = 4 * psi + K * psi / N
    zero3 = (4 + K) * psi / N
    
    print(f"\n70B, N=16 GPU:")
    print(f"  ZeRO-1: {zero1:.1f} GB per GPU")
    print(f"  ZeRO-3: {zero3:.1f} GB per GPU")
    print(f"  Difference: {zero1 - zero3:.1f} GB")
    print(f"\n  ZeRO-1 장점: params (full) 로 forward 계산이 즉시 가능")
    print(f"  ZeRO-3 장점: forward param AllGather 시에만 load → peak memory 낮음")
```

---

## 🔗 실전 활용

### 1. DeepSpeed ZeRO-1 Config

```json
{
  "zero_optimization": {
    "stage": 1,
    "contiguous_gradients": true,
    "reduce_scatter": true,
    "overlap_comm": true,
    "offload_optimizer": {
      "device": "none"
    }
  },
  "optimizer": {
    "type": "Adam",
    "params": {
      "lr": 1e-4,
      "betas": [0.9, 0.999]
    }
  }
}
```

**주요 설정**:
- `stage: 1` — ZeRO-1 활성화 (optimizer state sharding)
- `contiguous_gradients: true` — gradient buffer 최적화
- `overlap_comm: true` — 통신-계산 overlap 활성화

### 2. 언제 ZeRO-1 이 적합한가?

| 조건 | 권장 |
|------|------|
| 메모리가 DDP 로 부족하지만, 모든 param 이 forward 에 필요 | ✅ ZeRO-1 |
| 통신 bandwidth 가 충분 (≥ 100 GB/s) | ✅ ZeRO-1 |
| 메모리가 극도로 부족 (10-20 GPU worth) | ❌ ZeRO-3 권장 |
| Single-node (8 A100 80GB) | ✅ ZeRO-1 가능 |

### 3. ZeRO-1 vs DDP

| 항목 | DDP | ZeRO-1 |
|------|-----|--------|
| 메모리 | 16ψ | 4ψ + Kψ/N |
| 통신 | AllReduce params (ring) | AllReduce grads + AllGather params |
| Forward 준비 | 자동 (param 이미 replica) | AllGather 필요 (단, 매우 빠름) |
| 구현 복잡도 | 낮음 | 중간 (DeepSpeed 추상화) |

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| AllReduce 의 동기 (모든 rank 이 동시 실행) | Network congestion 시 일부 rank blocking |
| Gradient 가 summation 형태 (minibatch aggregation) | Stochastic gradient descent 특성 |
| Parameters 가 정확히 N 등분 가능 | 실제로 embedding 등은 불균형 가능 |
| Ring topology 가정 | 다른 topology (tree, fat-tree) 는 다름 |
| FP32 master 의 정확도 가정 | Gradient accumulation 시 오차 누적 가능 |

---

## 📌 핵심 정리

$$\boxed{M_{\text{ZeRO-1}} = 4\psi + \frac{K\psi}{N} \quad (K = 12)}$$

| 구성 | 크기 | 역할 |
|------|------|------|
| FP16 params | 2ψ | Forward/backward computation |
| FP16 grads | 2ψ | Gradient accumulation |
| Optimizer state (sharded) | Kψ/N | Adam m, v, master per rank |
| **Per-rank 감소** | 16ψ → 4ψ+Kψ/N | K/N factor |

**70B, N=16: 1120 GB → 332.5 GB (70% 감소, 여전히 크지만 실행 가능)**

---

## 🤔 생각해볼 문제

**문제 1** (기초): ZeRO-1 의 Step 3 (Local Optimizer Step) 에서 각 rank 가 자신의 partition 만 업데이트할 때, 다른 rank 의 gradient 정보는 어디서 얻는가?

<details>
<summary>해설</summary>

**답**: Step 2 의 **AllReduce Gradients**.

- AllReduce 후, 모든 rank 에서 **각 partition 에 대한 summed gradient** 를 가짐
- 즉, rank 0 은 ∂L/∂θ_0 를 받음 (모든 batch 에서 sum 된 값)
- rank 1 은 ∂L/∂θ_1 을 받음, ...

**수식**:
$$
\bar{g}_i = \sum_{\text{all batches}} \frac{\partial L}{\partial \theta_i}
$$

AllReduce 의 정의 = 모든 rank 에서 same result. 따라서 rank $i$ 는 자신의 gradient ∂L/∂θ_i 를 정확하게 가짐 $\square$

</details>

**문제 2** (심화): ZeRO-1 에서 AllGather parameters 대신 AllReduce 를 쓰면 안 되는가? (즉, 각 rank 가 자신의 updated parameter 만 유지)

<details>
<summary>해설</summary>

**이론적으로는 가능하지만, 실제로는 불가능한 이유**:

ZeRO-1 의 forward pass 는 **전체 model** 을 compute 함.
$$
y = \text{forward}(\theta) = f(\theta_0, \theta_1, \theta_2, \theta_3)
$$

따라서:
- Rank 0 은 $\theta_0$ 만 owns → forward 계산 불가능
- $\theta_1, \theta_2, \theta_3$ 가 필요 → 다른 rank 로부터 fetch

**AllGather 의 필연성**: 모든 rank 가 forward 를 독립적으로 실행하려면 **full parameter replica** 필수.

**대안**: Parameter 를 전혀 AllGather 하지 않고, forward 를 **분산 계산** (Ch6 에서 다룸) → ZeRO-3 의 아이디어.

$\square$

</details>

**문제 3** (논문 비평): Rajbhandari et al. 2020 은 ZeRO-1 의 통신 오버헤드가 "negligible" 이라고 주장했다. 70B 모델에서 AllGather parameters 비용 (약 2P bytes) 은 얼마나 되는가? 이것이 정말 negligible 한가?

<details>
<summary>해설</summary>

**계산**:

70B, N=16, P=70B × 2 bytes (FP16) = 140 billion bytes

AllGather parameters:
$$
\text{Cost} = 2(N-1) P / N = 2 \times 15 \times 140 / 16 \approx 262.5 \text{ GB}
$$

**비용 분석**:

- **Bandwidth 가정**: 100 GB/s (NVLink-3 intra-node, 낮은 가정)
- **시간**: 262.5 GB / 100 GB/s = **2.625 초**

- **Compute 시간** (FP16 forward/backward, 70B, BS=1, seq=2048):
  - FLOPs: $\sim 2 \times 70B \times 2048 \times 2 = 573$ trillion FLOPs
  - Throughput (A100): $\sim 300$ TFLOP/s
  - Time: 573T / 300T ≈ **1.9 초**

**결론**: 
- **AllGather 시간 (2.6초) > Compute 시간 (1.9초)**
- Negligible 하지 **않음** — 통신이 critical path 를 지배!

**Rajbhandari 의 의도**:
- "redundant communication (AllReduce) 를 피했다" 는 의미
- DDP AllReduce 와 비교하면 같은 양의 통신이지만, **one-way (AllGather)** 로 더 효율적 가능

→ 실제로는 통신이 여전히 bottleneck, 따라서 ZeRO-2 (gradient shard) 와 ZeRO-3 (parameter shard) 의 동기 $\square$

</details>

---

<div align="center">

[◀ 이전: 01. ZeRO 의 Motivation](./01-zero-motivation.md) | [📚 README](../README.md) | [다음: 03. ZeRO-2 Gradient Sharding ▶](./03-zero-2-grad-shard.md)

</div>
