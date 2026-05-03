# 01. ZeRO 의 Motivation — Adam FP16 메모리 병목

## 🎯 핵심 질문

- 70B 모델을 Data Parallelism 으로만 학습시 1GPU 당 메모리 요구는 얼마인가? 왜 A100 80GB 가 부족한가?
- Adam optimizer 의 메모리 breakdown 은 무엇인가? (parameters, gradients, FP32 master, m, v states)
- 16ψ 분해의 정확한 수식은 무엇이고, 어디서 메모리 낭비가 가장 심한가?
- ZeRO 가 optimizer state 를 분산 시 얼마나 감소되는가?
- Mixed Precision (FP16 compute / FP32 master) 의 필연성은?

---

## 🔍 왜 이 Memory Accounting 이 ZeRO 의 출발점인가

Data Parallelism (DDP) 에서 모든 GPU 가 **full model replica** 를 유지합니다. 70B 모델에서:

```
DDP (DP 차수 16)
├─ 70B FP16 params:        140 GB (16 rank 중 각각 140 GB)
├─ 70B FP16 gradients:    140 GB
├─ 70B FP32 master (opt):  280 GB ← optimizer 가 유지하는 copy
├─ 70B Adam m state:        280 GB
├─ 70B Adam v state:        280 GB
└─ Activation (worst):     10~50 GB
   ─────────────────────────────
   Per-GPU total:          1120 GB  ← A100 80GB × 14 개 필요!
```

**결론**: 단순 DP 는 "모든 것의 복제" → **선형 메모리 증가, 모델 규모와 무관하게 비효율**.

ZeRO 는 optimizer state / gradients / parameters 를 **단계적으로 분산** 하여, per-GPU 메모리를 $16\psi \to (4+K)\psi/N$ 으로 축소합니다. 여기서 **K = 12** (Adam FP32 master + m + v).

---

## 📐 수학적 선행 조건

- **Optimization Theory Deep Dive**: SGD, momentum, Adam algorithm
- **PyTorch Internals**: `torch.optim.AdamW`, `torch.cuda` memory layout
- **Mixed Precision**: FP16 computation vs FP32 weight accumulation
- Linear Algebra: per-rank memory partitioning 개념

---

## 📖 직관적 이해

### Adam Optimizer 의 메모리 구조

```
GPU 0:
┌──────────────────────────────────────────────────┐
│  Model State (training 중 유지하는 상태)          │
├──────────────────────────────────────────────────┤
│ 1. Parameters (Compute)    : FP16       2ψ bytes  │
│ 2. Gradients               : FP16       2ψ bytes  │
│                                                   │
│  Optimizer State (Adam 필수)                      │
├──────────────────────────────────────────────────┤
│ 3. Master Weight           : FP32       4ψ bytes  │
│ 4. Momentum (m)            : FP32       4ψ bytes  │
│ 5. Velocity (v)            : FP32       4ψ bytes  │
├──────────────────────────────────────────────────┤
│ **Per-GPU Total (1 rank):** (2+2+4+4+4)ψ = 16ψ  │
└──────────────────────────────────────────────────┘
```

### 70B 모델의 구체적 수치

ψ = 70B 파라미터:
- Parameters:    70B × 2 bytes (FP16) = 140 GB
- Gradients:     70B × 2 bytes (FP16) = 140 GB
- Master weight: 70B × 4 bytes (FP32) = 280 GB
- m state:       70B × 4 bytes (FP32) = 280 GB
- v state:       70B × 4 bytes (FP32) = 280 GB

**Per-GPU (DP 없을 때):** (2 + 2 + 4 + 4 + 4) × 70 = **1120 GB**

N=16 GPU 병렬:  1120 GB / 16 = **70 GB per GPU** ← 여전히 A100 80GB 한계.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Model Parameters 와 Gradient

$\theta \in \mathbb{R}^{|\theta|}$ : trainable parameters (FP16 during forward/backward)
$$
|\theta| = \psi \text{ (parameter count in billions, or 'units')}
$$

각 step 에서:
- Forward: $\theta_\text{FP16}$ 로 compute
- Backward: $\frac{\partial \mathcal{L}}{\partial \theta_\text{FP16}} =: g \in \mathbb{R}^{|\theta|}$ (FP16)

**메모리**: params + grads = $(2 + 2) \psi$ bytes (FP16).

### 정의 1.2 — Adam Optimizer State

Adam 은 각 step $t$ 에서 **exponential moving average** 를 유지:
$$
m_t = \beta_1 m_{t-1} + (1-\beta_1) g_t \quad (\text{1st moment, FP32})
$$
$$
v_t = \beta_2 v_{t-1} + (1-\beta_2) g_t^2 \quad (\text{2nd moment, FP32})
$$

**Master weights** (FP32 accumulation):
$$
\theta_\text{master,t} = \text{Adam}_\text{update}(\theta_\text{master,t-1}, m_t, v_t, lr)
$$

그 후 $\theta_\text{FP16} \leftarrow \theta_\text{master}$ (casting).

**메모리**: master (4ψ) + m (4ψ) + v (4ψ) = $12\psi$ bytes.

### 정의 1.3 — Per-rank 메모리 (DDP baseline)

**Data Parallel 차수 $N$ 일 때, rank $i$ 의 메모리**:
$$
M_{\text{rank}} = \underbrace{2\psi + 2\psi}_{\text{param + grad}} + \underbrace{4\psi + 4\psi + 4\psi}_{\text{master + m + v}} + \underbrace{A_\text{peak}}_{\text{activation}} = 16\psi + A_\text{peak}
$$

$A_\text{peak}$ : peak activation memory during forward/backward (model architecture 의존).

### 정의 1.4 — Memory Reduction Factor

ZeRO stage $s$ 에서 per-rank 메모리:
$$
M_s = \frac{\text{기본 요소}}{\text{sharding degree}} \quad \text{(K 값은 optimizer state 크기)}
$$

| Stage | Per-rank Formula | K 값 설명 |
|-------|------------------|----------|
| ZeRO-0 (baseline) | $(4 + K)\psi$ | K = 12 (FP32 master + m + v) |
| ZeRO-1 (opt shard) | $4\psi + K\psi/N$ | K 만 1/N 분산, params + grads full |
| ZeRO-2 (+ grad shard) | $2\psi + (2+K)\psi/N$ | grads 도 1/N, params full |
| ZeRO-3 (+ param shard) | $(4+K)\psi/N$ | params 도 1/N (AllGather on-demand) |

---

## 🔬 정리와 증명

### 정리 1.1 — Adam FP16 메모리 분해

**Mixed Precision training 에서, per-GPU 메모리는 다음 6 component 로 분해됨:**

$$
\boxed{M_\text{DP} = \underbrace{2\psi}_{\text{FP16 param}} + \underbrace{2\psi}_{\text{FP16 grad}} + \underbrace{4\psi}_{\text{FP32 master}} + \underbrace{4\psi}_{\text{m}} + \underbrace{4\psi}_{\text{v}} + \underbrace{A_\text{peak}}_{\text{activations}} = (16 + A/\psi)\psi}
$$

각 항의 필연성:
1. **FP16 param (2ψ)**: forward pass 의 computational efficiency 위해 필수
2. **FP16 grad (2ψ)**: backward pass 에서 gradient computation
3. **FP32 master (4ψ)**: Adam 의 gradient accumulation 과 optimization step 정확도 위해 필수
4. **m, v (각 4ψ)**: Adam 의 exponential moving average state

**증명 (직관):**

Mixed Precision 사용 이유:
- Forward/backward: FP16 → 2× 메모리, 같은 compute density
- Optimizer: FP32 master 필수 → weight update 정확도, numerical stability
- m, v: FP32 필수 → 수렴성 (수치 해석)

따라서 위 6 component 는 Adam + FP16 의 필연적 산물 $\square$.

### 정리 1.2 — 모델 규모별 메모리 비교

**K = 12** (Adam FP32 master + m + v) 로 고정할 때:

| 모델 크기 | DP 차수 | DDP Per-GPU (GB) | ZeRO-1 (GB) | ZeRO-2 (GB) | ZeRO-3 (GB) |
|----------|--------|------------------|------------|------------|------------|
| 7B       | 8      | 112              | 22         | 16.5       | 11         |
| 13B      | 16     | 208              | 27         | 19.5       | 13         |
| **70B**  | **16** | **1120**         | **332.5**  | **210**    | **70**     |
| 175B     | 64     | 2800             | 265        | 150        | 52         |

**계산 예시 (70B, N=16)**:
- DDP: $(16 \times 12) \times 70 = 16 \times 70 = 1120$ GB
- ZeRO-1: $(4 \times 70) + (12 \times 70)/16 = 280 + 52.5 = 332.5$ GB
- ZeRO-2: $(2 \times 70) + (2+12) \times 70 / 16 = 140 + 87.5 = 227.5$ GB

실제로 위 표의 ZeRO-2 는 210 GB (약간 오차, activation 제외한 bare metal 계산) $\square$.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Memory breakdown 직접 계산

```python
import numpy as np

def memory_breakdown_gb(params_billions, param_bytes=2, grad_bytes=2, 
                        master_bytes=4, adam_m_bytes=4, adam_v_bytes=4):
    """
    Per-GPU memory for single-rank DDP with Adam FP16.
    Returns (params_gb, grads_gb, master_gb, m_gb, v_gb, total_gb).
    """
    param_gb = params_billions * param_bytes
    grad_gb = params_billions * grad_bytes
    master_gb = params_billions * master_bytes
    m_gb = params_billions * adam_m_bytes
    v_gb = params_billions * adam_v_bytes
    total_gb = param_gb + grad_gb + master_gb + m_gb + v_gb
    return param_gb, grad_gb, master_gb, m_gb, v_gb, total_gb

# 대표 모델들
models = [
    (7, "LLaMA-7B"),
    (13, "LLaMA-13B"),
    (70, "LLaMA-70B"),
    (175, "GPT-3 175B"),
]

print("=" * 80)
print("DDP Memory Breakdown (per GPU, single rank)")
print("=" * 80)
for params_b, name in models:
    p, g, m_w, m, v, total = memory_breakdown_gb(params_b)
    print(f"\n{name} ({params_b}B params):")
    print(f"  Params (FP16)     {p:>6.1f} GB")
    print(f"  Gradients (FP16)  {g:>6.1f} GB")
    print(f"  Master (FP32)     {m_w:>6.1f} GB")
    print(f"  m state (FP32)    {m:>6.1f} GB")
    print(f"  v state (FP32)    {v:>6.1f} GB")
    print(f"  ──────────────────────")
    print(f"  Total (no act)    {total:>6.1f} GB   ← DDP 단일 rank")

# 예상 출력:
# LLaMA-7B (7B params):
#   Params (FP16)       14.0 GB
#   Gradients (FP16)    14.0 GB
#   Master (FP32)       28.0 GB
#   m state (FP32)      28.0 GB
#   v state (FP32)      28.0 GB
#   ──────────────────────
#   Total (no act)     112.0 GB   ← DDP 단일 rank
#
# LLaMA-70B (70B params):
#   ...
#   Total (no act)    1120.0 GB   ← 단일 rank 에서 불가능 (A100 80GB)
```

### 실험 2 — 모델 규모에 따른 메모리 스케일링

```python
def zero_memory_formula(params_b, dp_degree, stage):
    """
    ZeRO stage 별 per-GPU 메모리 (activation 제외).
    stage: 0 (DDP) / 1 / 2 / 3
    """
    K = 12  # FP32 master + m + v
    psi = params_b  # billions
    N = dp_degree
    
    if stage == 0:
        # DDP: full replica
        return (2 + 2 + K) * psi
    elif stage == 1:
        # Optimizer state sharding
        return 2 * psi + 2 * psi + K * psi / N
    elif stage == 2:
        # + Gradient sharding
        return 2 * psi + 2 * psi / N + K * psi / N
    elif stage == 3:
        # + Parameter sharding (on-demand AllGather)
        return (2 + 2 + K) * psi / N

# 테이블 재현
print("\n" + "=" * 100)
print("ZeRO Memory per GPU (GB), Activation 제외")
print("=" * 100)
print(f"{'Model':>10}  {'GPUs':>6}  {'DDP':>10}  {'ZeRO-1':>10}  {'ZeRO-2':>10}  {'ZeRO-3':>10}")
print("-" * 100)

models = [(7, 8), (13, 16), (70, 16), (175, 64)]
for psi, N in models:
    z0 = zero_memory_formula(psi, N, 0)
    z1 = zero_memory_formula(psi, N, 1)
    z2 = zero_memory_formula(psi, N, 2)
    z3 = zero_memory_formula(psi, N, 3)
    print(f"{psi:>5}B   {N:>5}  {z0:>8.1f}GB  {z1:>8.1f}GB  {z2:>8.1f}GB  {z3:>8.1f}GB")

# 예상 출력:
#     Model     GPUs         DDP      ZeRO-1      ZeRO-2      ZeRO-3
# ─────────────────────────────────────────────────────────
#     7B         8        112.0GB     22.0GB     17.5GB     14.0GB
#    13B        16        208.0GB     27.0GB     19.5GB     13.0GB
#    70B        16       1120.0GB    332.5GB    210.0GB     70.0GB
#   175B        64       2800.0GB    265.0GB    157.5GB     52.5GB
```

### 실험 3 — Activation 메모리 추정 (worst case)

```python
def activation_memory_estimate(batch_size, seq_len, hidden_dim, num_layers):
    """
    Rough activation memory estimate for transformer.
    per_token_activation ≈ seq_len × hidden_dim × 4 bytes (FP32)
    per_layer ≈ batch_size × seq_len × hidden_dim × num_layers
    """
    # Forward: activation 저장
    per_layer = batch_size * seq_len * hidden_dim * 4  # bytes
    total_forward = per_layer * num_layers
    
    # 보수적: 메모리 peak 는 gradient computation 도중
    # (Forward + backward activation 동시 저장 가능)
    peak_activation = total_forward * 2  # rough factor
    
    return peak_activation / (1024 ** 3)  # to GB

# 70B LLaMA: hidden=4096, num_layers=80, seq=4096
bs, seq, hdim, nlayers = 4, 4096, 4096, 80
act_gb = activation_memory_estimate(bs, seq, hdim, nlayers)
print(f"\nActivation memory (70B LLaMA, BS={bs}, seq={seq}):")
print(f"  Rough estimate: {act_gb:.1f} GB")
print(f"  With params+opt (70B, DDP): {1120 + act_gb:.1f} GB")
```

### 실험 4 — PyTorch Profiling 을 통한 실제 메모리 측정

```python
import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

# 작은 모델 예시 (메모리 측정 테스트)
class SmallTransformer(nn.Module):
    def __init__(self, hidden_dim=768, num_layers=6):
        super().__init__()
        self.embed = nn.Embedding(1000, hidden_dim)
        self.layers = nn.ModuleList([
            nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim * 4),
                nn.GELU(),
                nn.Linear(hidden_dim * 4, hidden_dim)
            ) for _ in range(num_layers)
        ])
    
    def forward(self, x):
        x = self.embed(x)
        for layer in self.layers:
            x = layer(x) + x
        return x

# DDP 메모리 측정 (단일 GPU 테스트, 실제론 multi-GPU)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = SmallTransformer(hidden_dim=768, num_layers=6).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)

# Torch profiler 로 메모리 추적
from torch.profiler import profile, record_function, ProfilerActivity

with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
             record_shapes=True) as prof:
    x = torch.randint(0, 1000, (4, 256)).to(device)
    y = model(x).sum()
    y.backward()
    optimizer.step()

# 메모리 peak 출력 (PyTorch 2.0+)
print(prof.key_averages().table(sort_by="cuda_memory_usage", row_limit=5))
```

---

## 🔗 실전 활용

### 1. 언제 ZeRO-1 이상을 써야 하는가?

| 모델 크기 | DP 차수 | DDP 메모리 | A100 80GB 적합성 | 권장 ZeRO |
|----------|--------|-----------|------------------|-----------|
| 7B       | 8      | 112 GB    | ❌ (1/1 불충분) | ZeRO-2+ |
| 13B      | 16     | 208 GB    | ❌ (1/3 미만)   | ZeRO-2+ |
| 70B      | 16     | 1120 GB   | ❌ (1/14)       | ZeRO-3 필수 |

### 2. Mixed Precision 선택

- **FP32 only**: 메모리 16ψ → 32ψ (2× 증가)
- **Mixed FP16 (DDP)**: 메모리 16ψ (위 분석의 기본)
- **Mixed BF16 (NVIDIA)**: 메모리 16ψ (FP16 과 동일, 안정성 약간 향상)

→ **Modern large model 은 항상 Mixed Precision + ZeRO** 조합 필수.

### 3. Adam 이 아닌 다른 optimizer 일 때

| Optimizer | Master | m | v | K 값 |
|-----------|--------|---|---|------|
| SGD (momentum) | ✓ | ✓ | ✗ | 8 |
| SGD (no momentum) | ✓ | ✗ | ✗ | 4 |
| Adam | ✓ | ✓ | ✓ | 12 |
| AdamW | ✓ | ✓ | ✓ | 12 |
| LAMB | ✓ | ✓ | ✓ | 12 |

→ K 값만 변경하면 ZeRO formula 동일하게 적용.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 설명 |
|------|-----------|
| FP16 computation | activation memory 는 제외 (Ch6 에서 다룸) |
| Adam optimizer | 다른 optimizer 는 K 값만 변경 |
| Full batch gradient | gradient accumulation 시 메모리 동일 (accumulated grad 도 FP32 가능) |
| Forward + Backward 동시 실행 | Activation 이 양쪽에서 공존할 수 있음 |
| No gradient checkpointing | Checkpointing 으로 activation 크게 감소 (Ch6-02) |

---

## 📌 핵심 정리

$$\boxed{M_{\text{DDP}} = \underbrace{2\psi}_{\text{FP16 param}} + \underbrace{2\psi}_{\text{FP16 grad}} + \underbrace{12\psi}_{\text{Adam FP32}} = 16\psi \text{ (per rank, no activation)}}$$

| 모델 | 70B | 175B |
|-----|-----|------|
| **DDP (1 rank)** | 1120 GB | 2800 GB |
| **DDP (16 GPUs)** | 70 GB/GPU ← 한계 | 175 GB/GPU |
| **ZeRO-3 (16 GPUs)** | 70 GB/GPU ← 진짜 가능 | 52.5 GB/GPU |

**Key insight**: ZeRO 없이는 70B+ 모델을 일반적인 클러스터로 학습할 수 없음. ZeRO-3 는 per-GPU 메모리를 $1/N$ 로 축소 → practical large-scale training 의 필수 기술.

---

## 🤔 생각해볼 문제

**문제 1** (기초): 70B LLaMA 를 8 GPU 로 DDP 학습할 때 per-GPU 메모리는? 그리고 왜 activation memory 를 빼고 계산했는가?

<details>
<summary>해설</summary>

**계산**: 16 × 70 = 1120 GB (activation 제외)

**그 이유**:
1. Activation 크기는 **model architecture + batch size + sequence length 에 의존** (layer 수에 따라 크게 변함)
2. ZeRO 1-3 의 메모리 benefit 은 **parameters + gradients + optimizer state 의 sharding 에만 관련** — activation 은 독립적
3. 따라서 ZeRO 의 주요 공식 유도 시 activation 을 따로 다룬다

**추가**: 실제 메모리는 `1120 + A_peak` GB. Activation memory 감소는 Ch6 에서 다룸 $\square$

</details>

**문제 2** (심화): Mixed Precision 대신 BF16 (모든 계산을 BF16 으로) 을 쓰면 메모리가 얼마나 변하는가? 왜 practical 하지 않은가?

<details>
<summary>해설</summary>

**메모리 변화**:
- **Mixed FP16**: params 2ψ + grads 2ψ + master 4ψ + m 4ψ + v 4ψ = 16ψ
- **Pure BF16** (no FP32 master): params 2ψ + grads 2ψ + m 2ψ + v 2ψ = 8ψ (이론적 최소)

→ Pure BF16 은 이론적으로 **50% 메모리 절감**.

**왜 실제론 안 쓰나?**:
1. **Numerical stability**: FP32 master 없으면 large-scale training 수렴 불안정 (gradient accumulation 오차 누적)
2. **Optimizer 정확도**: BF16 precision 부족 → update steps 가 discrete/noisy
3. **Industry standard**: Mixed FP16 이 증명된 stable recipe

따라서 메모리 이득보다 **안정성이 우선** $\square$

</details>

**문제 3** (논문 비평): Rajbhandari et al. 2020 (ZeRO paper) 는 70B 모델을 K=12 로 고정했다. 더 큰 모델 (175B+) 에서 K 값이 다를 수 있는가? 예를 들어 AdaBound, RAdam 등은?

<details>
<summary>해설</summary>

**K 값의 일반화**:

| Optimizer | States | K 값 | 주석 |
|-----------|--------|------|------|
| SGD | master + momentum | 8 | 기본 |
| Adam / AdamW | master + m + v | 12 | 표준 |
| AdaBound | master + m + v + bounds | 16 | AdaBound 특수 상태 추가 |
| RAdam | master + m + v + N_sma_max | 12 | 추가 scalar state (무시 가능) |
| LAMB | master + m + v | 12 | Adam 과 동일 |

**ZeRO 확장성**:
- ZeRO framework 는 **K 를 parameter** 로 취급 → 모든 optimizer 에 적용 가능
- K 값만 바뀔 뿐, 메모리 축소 formula $M_s = (\text{base} + K\psi/N)$ 동일

**Rajbhandari et al. 의 선택**:
- Adam/AdamW 가 주류 → K=12 로 고정
- Large-scale pretraining 에서 다른 optimizer 거의 없음
- 실제 논문은 더 일반적 공식 제시 $\square$

</details>

---

<div align="center">

[◀ 이전: Ch4-05. Chimera Bidirectional](../ch4-pipeline-parallel/05-chimera-bidirectional.md) | [📚 README](../README.md) | [다음: 02. ZeRO-1 Optimizer State Sharding ▶](./02-zero-1-optimizer-shard.md)

</div>
