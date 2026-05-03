# 02. MoE Parallelism — Expert Parallelism 과 All-to-All 통신

## 🎯 핵심 질문

- **Mixture-of-Experts (MoE)** 가 dense Transformer 와 무엇이 다르고, 왜 **trillion-parameter** scaling 의 표준이 되었는가?
- **Top-$k$ routing** 이 token 을 어떤 기준으로 expert 로 dispatch 하고, 그 결과 발생하는 **all-to-all** 통신의 비용은?
- 모든 expert 가 균등하게 사용되도록 강제하는 **Load balancing auxiliary loss** $\mathcal{L}_\text{aux} = \alpha \cdot E \cdot \sum_i f_i \cdot P_i$ 의 수학적 동기는?
- **Expert Parallelism (EP)** 이 DP/TP/PP 와 어떻게 직교하며, **EP × DP × MP** 의 4 축 조합은 어떻게 작동하는가?
- GShard, Switch Transformer, DeepSpeed-MoE, Mixtral 8x7B 의 설계 결정 차이는?

---

## 🔍 왜 MoE 가 Trillion-Parameter Scaling 의 핵심인가

Dense Transformer 의 FLOPs 는 parameter 수 $N$ 에 정비례합니다 — $\text{FLOPs} \approx 6 \cdot N \cdot D$ (Chinchilla, $D$ training tokens). 따라서 1T params 모델은 7B 모델 대비 **150× compute** 를 요구합니다. 이 한계를 깨는 핵심 아이디어가 **conditional computation**:

> **각 token 은 전체 expert 중 일부 ($k=2$ 정도) 만 통과한다 → effective FLOPs 는 active expert 수에만 비례**

이로써 Mixtral 8×7B (47B total params, 13B active per token) 처럼 **active params << total params** 가 되어, dense 13B 모델의 latency 로 dense 47B 모델의 representation power 를 얻습니다. 그러나 그 대가로:

1. **Expert 간 token 분배가 불균등** → 일부 expert 만 과다 사용 (collapse)
2. **All-to-all communication** → token 을 owning rank 로 보냈다가 가져옴 (2× all-to-all per layer)
3. **Memory** → expert 가 많을수록 GPU 분산 필수 (Expert Parallelism)

| 항목 | Dense 47B | MoE 8×7B (Mixtral) |
|------|-----------|---------------------|
| Total params | 47B | 47B |
| Active params per token | 47B | 13B (top-2) |
| FLOPs per token | $6 \cdot 47\text{B}$ | $6 \cdot 13\text{B}$ |
| Memory (FP16) | 94 GB | 94 GB |
| Routing overhead | ✗ | All-to-all × 2 |
| Quality | baseline | ≈ baseline 또는 우월 |

---

## 📐 수학적 선행 조건

- **Ch1 — Collective Communication**: All-to-all 의 $O(N \cdot P/N) = O(P)$ per-rank 통신 비용, AllReduce 와의 비교
- **Ch2 — DDP**: DP group 의 정의, gradient sync
- **Ch3 — TP**: Tensor parallel 과의 직교성
- **Ch7-01 — 3D Parallelism**: world_size = DP × TP × PP × EP 의 축 분해
- **확률론**: softmax, top-$k$ sampling, expectation under categorical distribution

---

## 📖 직관적 이해

### Dense FFN vs MoE FFN

```
Dense FFN block:
  x → Linear(d→4d) → GELU → Linear(4d→d) → y
  모든 token 이 같은 weight 통과

MoE FFN block:
  x → Gating(d→E) → softmax → top-k selection
                                     │
                                     ↓
              expert_1   expert_2   expert_3 ... expert_E
                 │          │          │              │
                 (각 token 은 top-k=2 expert 만 통과)
                                     │
                                     ↓
                       weighted sum (gating prob × expert output)
                                     │
                                     ↓
                                     y
```

### All-to-All Token Dispatch

```
8 GPU, 8 expert (E=8, EP=8 → 1 expert per GPU), batch B token

각 GPU 의 token 들 → top-k routing → 각 token 은 어떤 expert 로 갈지 결정
                                            │
                                            ↓
                        ┌──── all-to-all #1 (dispatch) ────┐
                        │  token 을 owning expert 의       │
                        │  GPU 로 전송                     │
                        └─────────────────────────────────┘
                                            │
                                            ↓
                                expert forward (각 GPU 는 자기 expert 만)
                                            │
                                            ↓
                        ┌──── all-to-all #2 (combine) ─────┐
                        │  expert output 을 원래 GPU 로    │
                        │  반환                            │
                        └─────────────────────────────────┘
                                            │
                                            ↓
                                        weighted sum + 다음 layer
```

### Load Balance 가 깨질 때

```
이상적 (perfectly balanced):
  expert_0: ████████ (12.5% of tokens)
  expert_1: ████████
  ...
  expert_7: ████████

Collapsed (one expert dominates):
  expert_0: ████████████████████████ (90% of tokens)
  expert_1: █
  expert_2: ░ (거의 사용 안 됨, "dead expert")
  ...
```

Dead expert 는 학습되지 않고, 한 expert 의 capacity 가 초과 → **token drop** 또는 **overflow buffer** 필요. 이를 막기 위해 auxiliary loss 가 도입됨.

---

## ✏️ 엄밀한 정의

### 정의 7.2.1 — MoE Layer

$E$ 개 expert $\{e_1, \ldots, e_E\}$ (각 expert 는 동일 구조의 FFN), gating network $g: \mathbb{R}^d \to \mathbb{R}^E$. 입력 token $x \in \mathbb{R}^d$ 에 대해:

$$
h = g(x) \in \mathbb{R}^E, \quad p = \text{softmax}(h), \quad p_i = \frac{\exp(h_i)}{\sum_j \exp(h_j)}
$$

**Top-$k$ routing**: $\mathcal{T}_k(x) = \text{top-}k(\{p_i\}_{i=1}^E)$ — gating prob 상위 $k$ 개 expert.

**MoE output**:

$$
\text{MoE}(x) = \sum_{i \in \mathcal{T}_k(x)} \frac{p_i}{\sum_{j \in \mathcal{T}_k(x)} p_j} \cdot e_i(x)
$$

(top-$k$ prob 를 renormalize 한 weight 로 expert output 의 weighted sum)

### 정의 7.2.2 — Expert Capacity

각 expert 가 처리할 수 있는 token 수의 상한:

$$
C = \text{capacity\_factor} \cdot \frac{B \cdot k}{E}
$$

($B$ batch tokens, $k$ top-$k$, $E$ expert 수, capacity_factor $\geq 1$ — 보통 1.0–1.25)

Capacity 초과한 token 은 **drop** (skip MoE block, 곧장 residual connection 으로 통과).

### 정의 7.2.3 — Load Balancing Auxiliary Loss

$f_i = \frac{1}{B} \sum_{x \in \text{batch}} \mathbb{1}[i \in \mathcal{T}_k(x)]$ (expert $i$ 가 받은 token 비율),
$P_i = \frac{1}{B} \sum_{x \in \text{batch}} p_i(x)$ (expert $i$ 의 평균 gating prob).

$$
\mathcal{L}_\text{aux} = \alpha \cdot E \cdot \sum_{i=1}^{E} f_i \cdot P_i
$$

($\alpha$ 는 보통 0.01, $E$ 곱은 $f$ uniform 시 $\mathcal{L}_\text{aux} = \alpha$ 가 되도록 정규화)

### 정의 7.2.4 — Expert Parallelism (EP)

EP degree $= E_\text{GPU}$, 각 GPU 가 $E / E_\text{GPU}$ 개 expert 보유. 보통 $E_\text{GPU} = E$ (1 expert per GPU). **All-to-all** 로 token 을 owning GPU 로 dispatch + combine.

---

## 🔬 정리와 증명

### 정리 7.2.1 — Load Balancing Loss 의 minimizer

**정리**. 모든 expert 가 균등하게 사용 ($f_i = k/E, \forall i$) 되고 gating prob 도 균등 ($P_i = k/E, \forall i$) 일 때 $\mathcal{L}_\text{aux}$ 가 최소.

**증명**. Cauchy-Schwarz 부등식: $\sum_i f_i P_i \geq (\sum_i \sqrt{f_i P_i})^2 / E$. $f, P$ 의 합이 각각 $k$ (top-$k$ 이므로) 로 고정되었을 때, $\sum_i f_i P_i$ 는 두 분포가 모두 uniform 일 때 (즉 $f_i = P_i = k/E$) **최소** 값 $E \cdot (k/E)^2 = k^2/E$ 를 가짐. 따라서 $\mathcal{L}_\text{aux} = \alpha \cdot E \cdot k^2/E = \alpha k^2$ 가 minimum. $\square$

> 이는 $\mathcal{L}_\text{aux}$ 가 expert utilization 의 **uniformity** 를 직접 강제함을 의미합니다. Gradient 가 $f_i, P_i$ 가 large 인 expert 의 gating logit 을 down-weight 하는 방향으로 작동.

### 정리 7.2.2 — All-to-All 통신량

**정리**. EP=$E_\text{GPU}$, batch token 수 $B$, hidden dim $d$, top-$k$ routing 일 때, MoE layer 당 dispatch + combine 의 per-rank 통신량은:

$$
T_\text{a2a} = 2 \cdot \frac{B \cdot k \cdot d \cdot 2\,\text{B/byte}}{E_\text{GPU}} \cdot (E_\text{GPU} - 1)
$$

**증명**. Dispatch: 각 rank 의 $B \cdot k$ token 중 $1/E_\text{GPU}$ 만 자기 expert (no transfer), 나머지 $(E_\text{GPU}-1)/E_\text{GPU}$ 는 다른 rank 로 전송. 각 token 은 $d$ dim × 2 bytes (FP16) → $\frac{B \cdot k \cdot 2d}{E_\text{GPU}} \cdot (E_\text{GPU}-1)$. Combine 도 같은 양 (대칭). 총 2 배. $\square$

> 비교: Dense FFN 의 통신량 0 (TP 가 없으면). MoE 는 매 layer 당 2 all-to-all overhead — node-internal (NVLink) 한정 권장.

### 정리 7.2.3 — Expert Parallelism 의 메모리 절감

**정리**. EP=$E_\text{GPU}$ 시, FFN 의 per-GPU parameter memory 는 $1/E_\text{GPU}$ 로 감소.

**증명**. FFN params 는 expert 들로 균등 분할, 각 GPU 는 $E/E_\text{GPU}$ 개만 보유 → $E$ 가 $E_\text{GPU}$ 의 배수이고 모든 expert 동일 크기일 때 trivially $1/E_\text{GPU}$ shard. $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Top-$k$ Gating 과 Load Balance Loss 시뮬레이션

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class TopKGate(nn.Module):
    def __init__(self, d, E, k=2):
        super().__init__()
        self.gate = nn.Linear(d, E, bias=False)
        self.k, self.E = k, E

    def forward(self, x):
        # x: (B, d)
        logits = self.gate(x)            # (B, E)
        probs  = F.softmax(logits, -1)   # (B, E)
        topk_p, topk_i = probs.topk(self.k, dim=-1)   # (B, k)
        topk_p = topk_p / topk_p.sum(-1, keepdim=True)  # renormalize

        # Load balance auxiliary loss
        # f_i = fraction of tokens assigned to expert i
        # P_i = average gating prob for expert i
        mask = torch.zeros_like(probs).scatter_(-1, topk_i, 1.0)
        f = mask.mean(0)            # (E,)
        P = probs.mean(0)           # (E,)
        L_aux = self.E * (f * P).sum()
        return topk_p, topk_i, L_aux

torch.manual_seed(0)
B, d, E, k = 1024, 256, 8, 2
gate = TopKGate(d, E, k)
x = torch.randn(B, d)
topk_p, topk_i, L_aux = gate(x)
print(f"L_aux (no training)   : {L_aux.item():.4f}  ← uniform 이 아니라 {k**2/E*E :.2f} 보다 큼")
print(f"f distribution         : {torch.bincount(topk_i.flatten(), minlength=E).float()/B/k}")
# 학습 전 L_aux 는 k^2 = 4 근처 (E=8 normalized), uniform 시 minimum
```

### 실험 2 — All-to-All Token Dispatch 시간 측정

```python
import torch.distributed as dist, time

def measure_a2a(rank, world_size, B=1024, d=4096, k=2):
    # 각 rank 가 B token 보유, dispatch 시 (B*k/world_size) 가 자기 expert
    tokens = torch.randn(B * k, d, device=rank).bfloat16()
    chunks = list(tokens.chunk(world_size, dim=0))  # 각 chunk → 다른 rank 로
    out = [torch.empty_like(c) for c in chunks]

    torch.cuda.synchronize()
    t0 = time.time()
    for _ in range(10):
        dist.all_to_all(out, chunks)
    torch.cuda.synchronize()
    t = (time.time() - t0) / 10

    bytes_per_rank = B * k * d * 2 * (world_size - 1) / world_size  # bf16
    bw_GBs = bytes_per_rank / t / 1e9
    if rank == 0:
        print(f"a2a time={t*1000:.2f}ms, effective BW={bw_GBs:.2f} GB/s")

# torchrun --nproc_per_node=8 a2a_bench.py 로 실행
# 8-GPU NVLink: ~600 GB/s peak, 실측 200-400 GB/s
```

### 실험 3 — Expert Capacity 와 Token Drop

```python
def simulate_capacity(B, k, E, capacity_factor=1.0):
    """token 분배가 imbalanced 일 때 drop rate 측정"""
    # 시나리오: skewed routing (one expert dominant)
    skew = torch.tensor([0.4, 0.2, 0.1, 0.1, 0.05, 0.05, 0.05, 0.05])
    assignments = torch.multinomial(skew, B*k, replacement=True)
    counts = torch.bincount(assignments, minlength=E)

    capacity = int(capacity_factor * B * k / E)
    dropped = (counts - capacity).clamp(min=0).sum().item()
    print(f"capacity={capacity}, counts={counts.tolist()}, dropped={dropped} ({100*dropped/(B*k):.1f}%)")

simulate_capacity(B=1024, k=2, E=8, capacity_factor=1.0)
simulate_capacity(B=1024, k=2, E=8, capacity_factor=1.25)
simulate_capacity(B=1024, k=2, E=8, capacity_factor=2.0)
# capacity_factor 1.0 → drop ~25%
# capacity_factor 1.25 → drop ~10%
# capacity_factor 2.0  → drop ~0%   (그러나 메모리 2× 사용)
```

### 실험 4 — DeepSpeed-MoE config 예시

```python
# ds_config_moe.json
"""
{
  "train_batch_size": 64,
  "fp16": { "enabled": true },
  "zero_optimization": { "stage": 1 },
  "moe": {
    "enabled": true,
    "num_experts": 64,
    "top_k": 2,
    "min_capacity": 4,
    "capacity_factor": 1.25,
    "use_residual": false,
    "moe_param_group": true
  }
}
"""
# Mixtral-style: E=8, top-2; GShard 원본: E=2048, top-2 (extreme sparsity)
# DeepSpeed-MoE 의 expert_parallel_size 가 EP degree
```

---

## 🔗 실전 활용

| 모델 | $E$ | top-$k$ | active params | total params | EP | 발표 |
|------|-----|--------|----------------|--------------|----|------|
| GShard | 2048 | 2 | ~600M | 600B | 32-2048 | Lepikhin 2021 |
| Switch Transformer | 64-2048 | **1** | ~7B | 7B-1.6T | 64+ | Fedus 2022 |
| GLaM | 64 | 2 | 97B | 1.2T | 64 | Du 2022 |
| Mixtral 8x7B | 8 | 2 | 13B | 47B | 8 (or fewer) | Jiang 2024 |
| DBRX | 16 | 4 | 36B | 132B | 16 | Databricks 2024 |

**선택 가이드**:
- **소규모 (단일 node)**: Mixtral 스타일 (E=8, top-2) — 단순, EP=expert 수
- **중규모 (multi-node)**: GShard 스타일 (E=64-256), EP × DP 조합
- **trillion-class**: Switch top-1 (라우팅 단순화) + EP × MP × DP 4 축

---

## ⚖️ 가정과 한계

| 항목 | 한계 |
|------|------|
| **All-to-all 통신** | inter-node 시 InfiniBand bandwidth 가 병목 → EP 는 보통 intra-node |
| **Load imbalance** | aux loss 만으론 부족, capacity_factor 와 token drop 필요 |
| **Dead expert** | 일부 expert 가 전혀 사용되지 않을 위험 — random init 또는 noise 필요 |
| **Routing instability** | top-$k$ 의 hard selection → gradient 가 selected expert 에만 흐름, BPTT 불가능 (Jax/Soft routing 으로 완화) |
| **Inference latency** | active params 작아도 expert dispatch overhead → batched inference 시 불리 |
| **Fine-tuning 어려움** | MoE 는 pretraining 최적, fine-tune 시 expert collapse 빈번 (BTX 같은 reuse 기법) |

---

## 📌 핵심 정리

$$
\boxed{\;\text{MoE FFN}(x) = \sum_{i \in \mathcal{T}_k(x)} \frac{p_i}{\sum_{j \in \mathcal{T}_k} p_j}\, e_i(x), \quad \mathcal{L}_\text{aux} = \alpha\, E\, \sum_i f_i P_i\;}
$$

| 비교 | Dense | MoE (E expert, top-$k$) |
|------|-------|--------------------------|
| Active params per token | $N$ | $\frac{k}{E}\, N$ (FFN 부분) |
| FFN FLOPs per token | $\propto N$ | $\propto k \cdot N/E$ |
| FFN memory per GPU | $N$ | $N/\text{EP}$ |
| 통신 per layer | 0 (DP만) | 2 × all-to-all |
| 학습 안정성 | high | aux loss + capacity tuning 필요 |

**Recipe 요약**:
- $\alpha = 0.01$, $\text{capacity\_factor} = 1.25$, top-$k=2$ 가 GShard/Mixtral 표준
- EP $\leq$ NVLink-connected GPU 수 권장
- DP × EP 가 일반적 (TP 와 함께 쓰면 4D)

---

## 🤔 생각해볼 문제

### 문제 1 (기초)
$E=8$, top-$k=2$, $B=1024$ batch tokens 일 때, 완벽히 균등 분배되었을 때 expert 당 받는 token 수를 계산하고, capacity_factor=1.0 의 capacity 와 비교하라.

<details>
<summary>해설</summary>

총 routing 결정 = $B \cdot k = 2048$. 균등 분배 시 expert 당 $2048 / 8 = 256$ token. Capacity = $1.0 \cdot 256 = 256$ → 정확히 fit. 그러나 실제로는 분배가 약간 unbalanced 하므로 capacity_factor > 1 권장 (보통 1.25 → capacity 320).

</details>

### 문제 2 (심화)
정리 7.2.1 (uniformity minimizer) 의 증명에서 Cauchy-Schwarz 가 어떻게 적용되는지 명시적으로 풀어 쓰고, $f, P$ 의 합 제약 ($\sum f_i = \sum P_i = k$) 하에서 Lagrangian 으로 minimum 을 직접 구하라.

<details>
<summary>해설</summary>

Lagrangian: $L(f, P, \lambda, \mu) = E \sum_i f_i P_i - \lambda(\sum f_i - k) - \mu(\sum P_i - k)$.
$\partial L / \partial f_i = E P_i - \lambda = 0 \Rightarrow P_i = \lambda/E = \text{const}$.
$\partial L / \partial P_i = E f_i - \mu = 0 \Rightarrow f_i = \mu/E = \text{const}$.
즉 $f, P$ 모두 상수 (uniform), $f_i = P_i = k/E$. 이때 $\mathcal{L}_\text{aux} = \alpha \cdot E \cdot E \cdot (k/E)^2 = \alpha k^2$. Hessian 검증 (positive semi-definite) 으로 minimum 확인.

</details>

### 문제 3 (논문 비평)
Switch Transformer (Fedus 2022) 는 top-$k=1$ (각 token 이 단 1 expert 만 통과) 을 채택했다. 이로써 얻는 이점과 잃는 것을 정리하라. Mixtral 8x7B (Jiang 2024) 가 top-2 로 돌아온 이유는 무엇일까?

<details>
<summary>해설</summary>

**Top-1 의 이점**: (1) routing 단순화 — softmax 후 argmax 만, (2) 통신량 절반 (top-2 대비), (3) capacity 계산 단순. **잃는 것**: (1) gradient 가 1 expert 에만 흐름 → exploration 부족, (2) tie-breaking 어려움 (close gating prob), (3) representation diversity 감소.

**Mixtral 의 top-2 회귀**: ① 47B 같은 medium-scale 에서 quality 손실이 무시할 수 없음, ② top-2 의 weighted sum 이 ensemble effect 제공, ③ all-to-all overhead 가 modern hardware (H100 + NVSwitch) 에선 견딜 만함. 즉 trillion-scale 에선 top-1 (Switch), 100B-class 에선 top-2 (Mixtral) 가 sweet spot.

</details>

---

<div align="center">

[◀ 이전: 01. 3D Parallelism 통합](./01-3d-parallelism-integration.md) | [📚 README](../README.md) | [다음: 03. Efficient Checkpointing 과 Resume ▶](./03-checkpointing-resume.md)

</div>
