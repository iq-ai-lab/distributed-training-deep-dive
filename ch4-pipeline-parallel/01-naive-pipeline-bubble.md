# 01. Naive Pipeline 의 Bubble 문제

## 🎯 핵심 질문

- 단일 mini-batch 를 $P$ 개 GPU 에 순차 분할 (layer pipeline) 하면 왜 $(P-1)/P$ 의 GPU idle time 이 생기는가?
- 이 idle time 을 "bubble" 이라 부르는 이유는?
- $P = 8$ 일 때 87.5% bubble 이 의미하는 실제 비용은?
- 왜 직관적으로 보면 "그냥 병렬로 실행하면 P배 빠르지 않나" 인가?

---

## 🔍 왜 이 Bubble 이 분산 학습의 핵심 과제인가

Pipeline Parallelism 의 목표는 **모델 크기가 단일 GPU 메모리를 초과할 때 여러 GPU 에 layer 를 분할하여 학습**하는 것입니다. 그러나 단순한 sequential pipeline (forward 완료 → backward) 은 매 시점에 **정확히 하나의 GPU 만 active** 입니다:

```
GPU 0, 1, 2, ..., P-1 중 정확히 1개만 일함 → (P-1) × "비용 불변"
```

GPU 는 $\$$/hour 로 청구되므로, **idle 시간은 직접적 재정 손실**. 이 문서는 naive pipeline 의 bubble 을 정량화하고, 다음 문서의 GPipe, 1F1B 등이 왜 필수인지 동기를 부여합니다.

---

## 📐 수학적 선행 조건

- **기본 DNN**: forward pass, backward pass 개념
- **분산 학습 기초**: 단일 mini-batch 를 여러 GPU 에 분할하는 개념
- 간단한 점화식 및 합 공식
- (선택) Ch3 Tensor Parallelism 의 통신 시간 개념

---

## 📖 직관적 이해

### 왜 Sequential 인가

Naive pipeline 에서는:
1. **Stage 0** (GPU 0): input → layer 0,1,...,k0 → activation 생성
2. **Stage 1** (GPU 1): activation (GPU 0으로부터) → layer k0+1,...,k1 → 다음 activation
3. ...
4. **Stage P-1** (GPU P-1): ...→ output logits

**Forward pass**: GPU 0 실행 → GPU 1 실행 → ... → GPU P-1 실행 (총 $P$ 시간)

**Backward pass**: GPU P-1 실행 → GPU P-2 실행 → ... → GPU 0 실행 (총 $P$ 시간)

**전체**: P + P = 2P 시간, 단 매 시점에 1개 GPU 만 active!

### Timeline 시각화

```
Time:     1   2   3   4   5   6   7   8   (P=4인 경우)
GPU 0:    F   .   .   .   B   .   .   .
GPU 1:    .   F   .   .   .   B   .   .
GPU 2:    .   .   F   .   .   .   B   .
GPU 3:    .   .   .   F   .   .   .   B

F = Forward, B = Backward, . = Idle
```

**관찰**: GPU 0 은 7/8 시간 idle, GPU 1 도 6/8 idle, ... GPU 3 도 7/8 idle.

### Bubble Ratio 직관

**Utilization**:
- 총 GPU-time = $P \times 2P = 2P^2$ (unit)
- **일한 시간** = $P + P = 2P$ (실제 연산)
- **Idle 시간** = $2P^2 - 2P = 2P(P-1)$

**Bubble ratio** (idle 비율):
$$\text{Bubble} = \frac{2P(P-1)}{2P^2} = \frac{P-1}{P}$$

예: $P = 8 \Rightarrow$ bubble $= 7/8 = 87.5\%$.

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Pipeline Stage 분할

DNN $\mathcal{N}$ 을 $P$ 개 stage 로 분할:
$$\mathcal{N} = \mathcal{N}_0 \circ \mathcal{N}_1 \circ \cdots \circ \mathcal{N}_{P-1}$$

- Stage $i$ (GPU $i$): layer $\ell_i$ 부터 $\ell_{i+1}-1$ 까지
- 각 stage 의 parameter 크기 ≈ 동일 (균형 분할)

### 정의 4.2 — Synchronous Forward-Backward Schedule

**Forward pass** ($F$):
1. GPU 0: input batch → $\mathcal{N}_0$ → activation $a_0$ (to GPU 1)
2. GPU 1: $a_0$ → $\mathcal{N}_1$ → activation $a_1$ (to GPU 2)
3. ...
4. GPU $P-1$: $a_{P-2}$ → $\mathcal{N}_{P-1}$ → logits

**Backward pass** ($B$): 역순으로 gradient 전파

$t_F$ = forward 시간/stage (unit), $t_B$ = backward 시간/stage.

### 정의 4.3 — Bubble Ratio

$$\text{Bubble ratio} = \frac{\text{time all GPU idle}}{(\text{forward} + \text{backward} \text{ time})} = \frac{(P-1) \cdot (t_F + t_B)}{P \cdot (t_F + t_B)} = \frac{P-1}{P}$$

**단위**: 없음 (비율), $\in [0, 1)$.

---

## 🔬 정리와 증명

### 정리 4.1 (Naive Pipeline Bubble)

단일 mini-batch 를 $P$ stage 로 순차 처리하는 경우, idle ratio 는:
$$\boxed{\text{Idle ratio} = \frac{P-1}{P}}$$

따라서 effective throughput 은 이상적 병렬화의 $\frac{1}{P}$ 에 불과함.

**증명**:

**Step 1 — Timeline 그리기.**
- Forward pass: GPU 0 at time $[0, t_F)$, GPU 1 at $[t_F, 2t_F)$, ..., GPU $P-1$ at $[(P-1)t_F, Pt_F)$
- Backward pass: GPU $P-1$ at $[Pt_F, Pt_F + t_B)$, ..., GPU 0 at $[Pt_F + (P-1)t_B, Pt_F + Pt_B)$

**Step 2 — 각 GPU 의 active 시간.**

GPU $i$ 는 다음 두 구간에서만 active:
- Forward: $[i \cdot t_F, (i+1) \cdot t_F)$ (길이 $t_F$)
- Backward: $[(P-1-i) \cdot t_B + Pt_F, (P-i) \cdot t_B + Pt_F)$ (길이 $t_B$)

Active 시간 = $t_F + t_B$.

**Step 3 — 전체 idle 계산.**

총 시간 = $Pt_F + Pt_B = P(t_F + t_B)$ (마지막 GPU 의 backward 끝까지).

사용된 GPU-unit 시간 = $P \times (t_F + t_B)$.

각 GPU 의 idle = $(t_F + t_B) - (t_F + t_B) = 0$ ??? (틀림)

**수정**: GPU $i$ 의 total idle 시간 = 전체 시간 - active 시간 = $P(t_F + t_B) - (t_F + t_B) = (P-1)(t_F + t_B)$.

**전체 idle 비율**:
$$\frac{\text{누적 idle}}{P \times \text{total time}} = \frac{P \times (P-1)(t_F + t_B)}{P \times P(t_F + t_B)} = \frac{P-1}{P} \quad \square$$

### 따름 정리 4.2 — Scale Law

bubble ratio 는 $P$ 에 대해 monotone increasing:

$$\frac{P-1}{P} = 1 - \frac{1}{P} \nearrow 1 \text{ as } P \to \infty$$

예:
- $P = 2$: 50%
- $P = 4$: 75%
- $P = 8$: 87.5%
- $P = 16$: 93.75%
- $P = 32$: 96.875%

**해석**: GPU 개수가 많을수록 거의 모든 GPU 가 idle → sequential bottleneck.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Bubble Ratio 시뮬레이션

```python
import numpy as np
import matplotlib.pyplot as plt

def simulate_naive_pipeline(P, t_f=1.0, t_b=1.0, n_iter=1):
    """
    Naive sequential forward-backward.
    Returns: (total_time, utilization_per_gpu, timeline)
    """
    timeline = np.zeros((P, 2*P))
    
    # Forward: GPU i active at time i
    for i in range(P):
        timeline[i, i] = 1  # GPU i does forward at time i
    
    # Backward: GPU P-1-i active at time P+i
    for i in range(P):
        timeline[P-1-i, P+i] = 1  # GPU P-1-i does backward at time P+i
    
    total_time = 2*P
    total_gpu_units = P * total_time
    utilized_gpu_units = (P * (1.0 + 1.0))
    idle_ratio = 1 - (utilized_gpu_units / total_gpu_units)
    
    return total_time, idle_ratio, timeline

P_values = [2, 4, 8, 16, 32]
idle_ratios = []

for P in P_values:
    _, idle, _ = simulate_naive_pipeline(P)
    theoretical = (P - 1) / P
    idle_ratios.append(idle)
    print(f"P={P:2d}: Idle={idle:.4f}, Theory={(P-1)/P:.4f}")
```

### 실험 2 — Timeline 시각화

```python
def visualize_timeline(P=4):
    timeline = {}
    for i in range(P):
        timeline[i] = {}
    
    for i in range(P):
        for t in range(2*P):
            if t == i:
                timeline[i][t] = 'F'
            else:
                timeline[i][t] = '.'
    
    for i in range(P):
        for t in range(2*P):
            gpu_idx = P - 1 - i
            if t == P + i:
                timeline[gpu_idx][t] = 'B'
            elif timeline[gpu_idx][t] != 'F':
                timeline[gpu_idx][t] = '.'
    
    print(f"\nNaive Pipeline (P={P})")
    print("Time:  ", " ".join(f"{t:2d}" for t in range(2*P)))
    for i in range(P):
        row = "GPU %d: " % i + " ".join(f"{timeline[i].get(t, '.')}" for t in range(2*P))
        print(row)
    
    active = sum(1 for i in range(P) for t in range(2*P) if timeline[i][t] != '.')
    total = P * 2 * P
    util = active / total
    print(f"\nUtilization: {active}/{total} = {util:.1%}, Bubble: {1-util:.1%}")

visualize_timeline(P=4)
```

**출력** (P=4):
```
Naive Pipeline (P=4)
Time:     0  1  2  3  4  5  6  7
GPU 0:    F  .  .  .  B  .  .  .
GPU 1:    .  F  .  .  .  B  .  .
GPU 2:    .  .  F  .  .  .  B  .
GPU 3:    .  .  .  F  .  .  .  B

Utilization: 8/32 = 25.0%, Bubble: 75.0%
```

### 실험 3 — 메모리 vs 성능 Trade-off

```python
def memory_usage_naive(batch_size, seq_len, hidden_dim, P):
    activation_memory_per_layer = batch_size * seq_len * hidden_dim * 4
    total_activations = activation_memory_per_layer * P
    param_memory = 100
    return total_activations + param_memory

for P in [2, 4, 8, 16]:
    bubble = (P - 1) / P
    print(f"P={P:2d}: Bubble={bubble:.1%}")
```

---

## 🔗 실전 활용

### 1. 왜 PP 가 필수인가

Naive TP (Ch3) 는 모든 layer 가 모든 GPU 에 복제 → 메모리 효율 0. PP 는 layer 분할로 메모리 절약하지만, bubble 이 문제.

### 2. 금전 비용 추정

- GPU A100 40GB: ~$3/hour on cloud
- $P = 8$, 배치 처리 1시간: $3 × 8 × 1 = \$24$
- 실제 일한 것: 1시간 (87.5% idle) → **실제 비용은 \$24이지만 계산량은 1/8**

### 3. 왜 GPipe, 1F1B 가 나왔는가

이 bubble 을 줄이기 위해 **micro-batching** (GPipe) 과 **1F1B schedule** (PipeDream) 이 제안됨.

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| 단일 mini-batch | 실제로는 여러 데이터 병렬화 쌍으로 실행 (Ch2) |
| Forward = Backward 시간 | 실제로는 backward ≈ 2× forward |
| Zero communication | 실제로는 GPU간 activation 전송 시간 필요 |
| 완벽한 균형 분할 | Layer 크기 불균형 시 일부 GPU 더 idle |

---

## 📌 핵심 정리

$$\boxed{\text{Naive Pipeline Bubble} = \frac{P-1}{P} \quad \Rightarrow \quad P=8 \text{ → } 87.5\% \text{ idle}}$$

| 요소 | 값 |
|------|------|
| 파이프라인 깊이 | $P$ |
| Forward + Backward 시간 | $2P$ unit |
| 각 GPU 활용 시간 | $2$ unit |
| 각 GPU idle 비율 | $(P-1)/P$ |
| **결론** | **sequential bottleneck** |

---

## 🤔 생각해볼 문제

**문제 1** (기초): $P = 128$ 일 때 naive pipeline 의 idle ratio 는? 이것이 의미하는 바는?

<details>
<summary>해설</summary>

$$\text{Idle ratio} = \frac{128 - 1}{128} = \frac{127}{128} \approx 99.22\%$$

128개 GPU 중 정확히 1개만 일하고 나머지 127개는 기다림. 1시간에 \$384 비용인데 실제 계산은 1분 상당 — **거의 모든 GPU 가 낭비**. $\square$

</details>

**문제 2** (심화): Forward 시간 $t_F$ 와 backward 시간 $t_B$ 가 다르고 $t_B \approx 2 t_F$ 라 하자. 이 경우 idle ratio 는?

<details>
<summary>해설</summary>

총 시간 = $Pt_F + 2Pt_F = 3Pt_F$. 각 GPU active = $t_F + 2t_F = 3t_F$.

**Idle ratio still = $(P-1)/P$** (동일).

**이유**: Bubble 은 GPU 개수에만 의존하며, forward/backward 비율과 무관. 핵심은 "한 번에 1개 GPU만 일함". $\square$

</details>

**문제 3** (논문 비평): Naive pipeline 이 P=2 일 때 idle ratio = 50% 라면, "그냥 2개 GPU 를 완전히 병렬화하면 2배 빠르지 않나?" 라고 하는 사람에게 뭐라 설명하겠는가?

<details>
<summary>해설</summary>

**문제**: 모델이 단일 GPU 메모리 초과 → Naive data parallel (Ch2) 불가.

**해결책**: 모델을 2로 쪼갬 (PP). 그런데 GPU 0 output → GPU 1 input (dependency) → GPU 0 끝난 후 GPU 1 시작. Pipeline 구조 때문에 병렬도는 낮음.

**차선책**: Micro-batching (다음 chapter) — 여러 mini-batch 를 겹치게 실행하여 bubble 감소. $\square$

</details>

---

<div align="center">

[◀ 이전: Ch3-05. TP 통신 비용 분석](../ch3-tensor-parallel/05-tp-communication-cost.md) | [📚 README](../README.md) | [다음: 02. GPipe 와 Micro-batching ▶](./02-gpipe-microbatching.md)

</div>
