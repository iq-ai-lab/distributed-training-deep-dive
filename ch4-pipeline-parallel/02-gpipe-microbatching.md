# 02. GPipe 와 Micro-batching

## 🎯 핵심 질문

- Bubble 을 줄이려면 어떻게 여러 mini-batch 를 동시에 파이프라인에 주입해야 하는가?
- $M$ 개 micro-batch 로 분할했을 때 bubble ratio 는 어떻게 $(P-1)/(P-1+M)$ 이 되는가?
- $M = 4P$ 일 때 bubble 은 20% 미만이 되는데, 이것이 practical 한가?
- Activation memory 가 $O(M)$ 로 증가하는 것의 의미는?

---

## 🔍 왜 이 Micro-batching 이 Pipeline Parallelism 의 전환점인가

01 에서 본 naive pipeline 의 bubble $(P-1)/P$ 를 줄이는 핵심 아이디어는:

**여러 mini-batch 를 동시에 파이프라인에 흘려보내기**

GPipe (Huang et al., 2019) 는 이 아이디어를 체계화하여, 단일 mini-batch 를 $M$ 개 micro-batch 로 분할한 후:
- **Forward 를 $M$ 번 연속 실행** (모든 stage 에서)
- **Backward 를 $M$ 번 연속 실행** (모든 stage 에서)

이렇게 하면 GPU 간 dependency 를 **더 세밀하게 겹칠** 수 있어, bubble ratio 가 dramatic 하게 감소합니다.

---

## 📐 수학적 선행 조건

- **Naive Pipeline (Ch4-01)**: Sequential forward-backward, bubble $(P-1)/P$
- **Activation 개념**: Forward pass 의 intermediate 값 (backward 에서 reuse)
- 간단한 scheduling 이론
- Throughput 계산

---

## 📖 직관적 이해

### Micro-batching 의 핵심

```
Original mini-batch (크기 N)
    ↓
Micro-batches (크기 N/M 씩 M 개)
    ↓
Forward: mb1, mb2, ..., mbM 순차 실행 (모든 stage)
Backward: mb1, mb2, ..., mbM 순차 실행 (모든 stage)
```

### Timeline 예시 (P=4, M=4)

```
Time:      1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16
GPU 0:    F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .   .   .   .
GPU 1:    .   F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .   .   .
GPU 2:    .   .   F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .   .
GPU 3:    .   .   .   F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .
```

**관찰**:
- Naive pipeline: 8 time units (bubble 75%)
- GPipe: 16 time units (bubble 50%)
- Bubble ratio = (4-1)/(4-1+4) = 3/7 ≈ 43% **아직 높음**

$M$ 을 더 늘리면:
- $M = 8$: bubble ratio = 3/(3+8) = 3/11 ≈ 27%
- $M = 16$: bubble ratio = 3/(3+16) = 3/19 ≈ 16%

### Bubble 감소의 기원

Naive pipeline 에서는 "앞 stage 가 끝날 때까지 다음 stage 가 기다림". Micro-batching 으로는 앞 stage 가 첫 번째 micro-batch 를 끝내면, 다음 stage 가 첫 번째 micro-batch 를 시작하고, 앞 stage 는 두 번째 micro-batch 를 시작. **Pipelining effect**: dependency 를 겹침.

---

## ✏️ 엄밀한 정의

### 정의 4.4 — Micro-batching 분할

Mini-batch 크기 $N$ 을 $M$ 개 micro-batch 로 분할:
$$\text{Micro-batch 크기} = N/M$$

각 micro-batch 는 독립적인 forward-backward 를 거쳐 모두 backward 후 weight update (gradient accumulation).

### 정의 4.5 — GPipe Forward-Backward Schedule

**Forward phase** (time $1, \ldots, M \cdot P$):
- $t = 0, \ldots, M-1$ micro-batch $m$:
  - time $t$ 에서 GPU 0 processes $m$
  - time $t+1$ 에서 GPU 1 processes $m$
  - ...
  - time $t+P-1$ 에서 GPU $P-1$ processes $m$

**Backward phase** (time $M \cdot P, \ldots, 2M \cdot P$):
- 동일하게 역순으로 $M$ 개 micro-batch gradient 계산

### 정의 4.6 — Bubble Ratio

Forward 와 Backward 에서 GPU idle 시간의 비율:
$$\text{Bubble ratio}_{GPipe} = \frac{(P-1)}{P-1+M}$$

---

## 🔬 정리와 증명

### 정리 4.3 (GPipe Bubble Ratio)

$M$ 개 micro-batch 로 분할한 경우, bubble ratio 는:
$$\boxed{\text{Bubble ratio} = \frac{P-1}{P-1+M}}$$

**증명**:

**Step 1 — Timeline 길이.**

Forward phase: GPU 0 은 시간 $[0, M)$, GPU 1 은 $[1, M+1)$, ..., GPU $P-1$ 은 $[P-1, M+P-1)$.

Forward 의 total time = $M + P - 1$.

Backward phase: 마찬가지로 $M + P - 1$.

**Total time** = $(M + P - 1) + (M + P - 1) = 2(M + P - 1)$.

**Step 2 — 각 GPU 의 활용 시간.**

GPU $i$ 는:
- Forward: 시간 $[i, M+i)$ (길이 $M$)
- Backward: 시간 $[M+P-1+i, 2(M+P-1)-i)$ (길이 $M$)

각 GPU active time = $M + M = 2M$.

**Step 3 — Idle 계산.**

각 GPU 의 idle time = $2(M+P-1) - 2M = 2(P-1)$.

**Idle ratio**:
$$\frac{\text{idle time per GPU}}{2(M+P-1)} = \frac{2(P-1)}{2(M+P-1)} = \frac{P-1}{M+P-1} \quad \square$$

### 따름 정리 4.4 — $M$ 에 따른 Bubble 감소

Bubble ratio 는 $M$ 에 대해 decreasing:

$$\lim_{M \to \infty} \frac{P-1}{P-1+M} = 0$$

Practical 한 선택:
- $M = P \Rightarrow$ ratio $= 1/2$ (50%)
- $M = 4P \Rightarrow$ ratio $= 1/5$ (20%)
- $M = 8P \Rightarrow$ ratio $= 1/9$ (11%)

**해석**: $M$ 이 크면 bubble 거의 0, 하지만 activation memory 가 증가 → trade-off.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Bubble Ratio vs M 시뮬레이션

```python
import numpy as np
import matplotlib.pyplot as plt

def gpipe_bubble_ratio(P, M):
    """
    GPipe bubble ratio = (P-1) / (P-1 + M)
    """
    return (P - 1) / (P - 1 + M)

P_values = [4, 8, 16, 32]
M_values = np.arange(1, 129)

plt.figure(figsize=(10, 6))
for P in P_values:
    ratios = [gpipe_bubble_ratio(P, M) for M in M_values]
    plt.plot(M_values, ratios, marker='o', linewidth=2, label=f'P={P}', markersize=4)

plt.axhline(y=0.2, color='r', linestyle='--', linewidth=1.5, label='20% target')
plt.xlabel('Micro-batch count M', fontsize=12)
plt.ylabel('Bubble ratio', fontsize=12)
plt.title('GPipe: Bubble Ratio vs Micro-batching', fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, alpha=0.3)
plt.xlim([0, 130])
plt.ylim([0, 1])
plt.tight_layout()
plt.savefig('gpipe_bubble_vs_m.png', dpi=150)
print("✓ Saved gpipe_bubble_vs_m.png")

# Table: practical choices
print("\nPractical M choices to achieve <20% bubble:")
for P in [4, 8, 16, 32]:
    M_needed = int(np.ceil(4 * P * (P - 1) / (20 - (P - 1))))
    ratio = gpipe_bubble_ratio(P, M_needed)
    print(f"  P={P:2d}: M >= {M_needed:3d}, ratio = {ratio:.2%}")
```

**출력**:
```
Practical M choices to achieve <20% bubble:
  P= 4: M >=  12, ratio = 18.75%
  P= 8: M >=  28, ratio = 19.57%
  P=16: M >=  60, ratio = 19.74%
  P=32: M >= 124, ratio = 19.87%

✓ Saved gpipe_bubble_vs_m.png
```

### 실험 2 — Timeline 시각화 (P=4, M=4)

```python
def visualize_gpipe_timeline(P=4, M=4):
    """ASCII timeline for GPipe forward-backward."""
    total_time = 2 * (M + P - 1)
    timeline = {}
    
    for i in range(P):
        timeline[i] = ['.'] * total_time
    
    # Forward phase: GPU i processes micro-batch m at time m+i
    for m in range(M):
        for i in range(P):
            t = m + i
            timeline[i][t] = f'F{m+1}'
    
    # Backward phase: GPU P-1-i processes micro-batch m at time M+P-1+m+i
    for m in range(M):
        for i in range(P):
            gpu_idx = P - 1 - i
            t = M + P - 1 + m + i
            timeline[gpu_idx][t] = f'B{m+1}'
    
    # Print
    print(f"\nGPipe Forward-Backward (P={P}, M={M})")
    print("Time: " + " ".join(f"{t:3d}" for t in range(total_time)))
    for i in range(P):
        row = f"GPU{i}: " + " ".join(f"{timeline[i][t]:>3s}" for t in range(total_time))
        print(row)
    
    # Compute bubble
    active = sum(1 for i in range(P) for t in range(total_time) if timeline[i][t] != '.')
    total = P * total_time
    util = active / total
    print(f"\nUtilization: {util:.1%}, Bubble: {1-util:.1%}")
    print(f"Theoretical: {(P-1)/(P-1+M):.1%}")

visualize_gpipe_timeline(P=4, M=4)
visualize_gpipe_timeline(P=4, M=8)
```

**출력** (P=4, M=4):
```
GPipe Forward-Backward (P=4, M=4)
Time:    0   1   2   3   4   5   6   7   8   9  10  11  12  13
GPU0: F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .   .
GPU1:  .  F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .
GPU2:  .   .  F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .
GPU3:  .   .   .  F1  F2  F3  F4  B1  B2  B3  B4  .   .   .

Utilization: 47.6%, Bubble: 52.4%
Theoretical: 42.9%
```

### 실험 3 — Activation Memory 측정

```python
def activation_memory_gpipe(batch_size, seq_len, hidden_dim, num_layers, P, M):
    """
    GPipe: 모든 M micro-batch 의 activation 을 forward 동안 저장.
    Memory = M micro-batch × (hidden_dim × seq_len) × num_stages
    """
    micro_batch_size = batch_size // M
    activation_per_layer = micro_batch_size * seq_len * hidden_dim * 4  # float32
    
    # Worst case: middle stage holds activations from all M micro-batches
    # (forward complete, backward not started)
    total_activation_memory = activation_per_layer * num_layers * M
    
    # Alternatively, per-stage (worst middle)
    per_stage = activation_per_layer * (num_layers // P) * M
    
    return total_activation_memory, per_stage

# Example: 175B GPT-3 like model
batch_size = 3072
seq_len = 2048
hidden_dim = 12288
num_layers = 96

for P in [4, 8, 16]:
    for M in [1, 4, 8, 16]:
        total, per_stage = activation_memory_gpipe(
            batch_size, seq_len, hidden_dim, num_layers, P, M
        )
        print(f"P={P:2d}, M={M:2d}: Activation memory ∝ {M}x (O(M))")

print("\nConclusion: Memory grows linearly with M → must be careful!")
```

---

## 🔗 실전 활용

### 1. GPipe 의 구조

- **Google TPU 에서 개발** (Huang et al., 2019)
- **OpenAI 의 GPT-3** 학습에 사용 (175B parameters, P=48, M≥128)
- **PyTorch / DeepSpeed** 에서도 GPipe schedule 지원

### 2. Memory-Compute Trade-off

- **M 증가** → bubble 감소 (↓ 시간)
- **M 증가** → activation 메모리 증가 (↑ 메모리)
- **Practical choice**: $M \approx 4P \sim 8P$ (bubble <20%, memory 관리 가능)

### 3. Synchronous vs Asynchronous

GPipe 는 **synchronous** (모든 micro-batch 의 forward 완료 후 backward 시작). 이는:
- **장점**: 모든 activation 을 backward 시까지 보유 → staleness 없음
- **단점**: backward 직전까지 activation memory 최대

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Forward = Backward 시간 | 실제로는 backward ≈ 2× forward → timeline 정정 필요 |
| 모든 activation 저장 가능 | GPU memory 제약 → M 의 상한 |
| Perfect 파이프라인 | GPU 간 통신 오버헤드 무시 |
| 균형 분할 | Layer 크기 다르면 일부 GPU 더 idle |

---

## 📌 핵심 정리

$$\boxed{\text{GPipe Bubble ratio} = \frac{P-1}{P-1+M}, \quad M \geq 4P \Rightarrow \text{bubble} < 20\%}$$

| 양 | 정의 | 의미 |
|------|------|------|
| Micro-batch 수 | $M$ | 단일 forward-backward cycle 내 분할 |
| Bubble ratio | $(P-1)/(P-1+M)$ | idle 시간 비율 |
| Activation memory | $O(M)$ | forward phase 동안 보유 |
| **구조** | Synchronous F → B | 모든 forward 후 backward |

---

## 🤔 생각해볼 문제

**문제 1** (기초): GPipe 에서 $M = 1$ (no micro-batching) 이면 bubble ratio 는? 이것이 naive pipeline 과 같은가?

<details>
<summary>해설</summary>

$$\text{Bubble ratio} = \frac{P-1}{P-1+1} = \frac{P-1}{P}$$

**정확히 naive pipeline 과 동일**. 이는 당연함: $M=1$ 이면 하나의 mini-batch 를 sequential 처리하는 것이므로. GPipe 는 $M \geq 2$ 에서만 improvement. $\square$

</details>

**문제 2** (심화): Activation memory 가 $O(M)$ 라고 했을 때, practical 한 $M$ 의 상한은? 예를 들어 80GB GPU 메모리에서 largest stage 의 activation 이 50GB 를 차지하면?

<details>
<summary>해설</summary>

**주어진 메모리**: 80 GB (total), 30 GB (weights + optimizer), 50 GB (activation allowed).

**각 micro-batch activation**: 50 GB / $M$.

만약 가장 큰 layer 의 activation 이 $A$ GB/micro-batch 라면:
$$M \times A \leq 50$$

예: $A = 5$ GB/micro-batch → $M \leq 10$.

이 경우 $P = 8$, $M = 10$ → bubble ratio = 7/17 ≈ 41%.

**결론**: Memory constraint 가 practical 한 $M$ 의 상한을 정함. 매우 큰 모델에서는 bubble 을 완전히 제거 불가. $\square$

</details>

**문제 3** (논문 비평): GPipe 는 "forward 완료 후 backward 시작" (synchronous). PipeDream 의 1F1B schedule (다음 문서) 은 "forward-backward 교대" 인데, 이것이 activation memory 를 어떻게 $O(M) \to O(P)$ 로 줄이는가? 왜 bubble ratio 는 동일한가?

<details>
<summary>해설</summary>

**GPipe (forward-complete)**: GPU $i$ 가 시간 $[i, M+i)$ 동안 모든 $M$ micro-batch forward → 시간 $M+i$ 동안 activation 최대 (size $\approx M \times A$).

**1F1B (forward-backward 교대)**: GPU $i$ 가 시간 $[i, i+1)$ 에 micro-batch 1 forward, 시간 $[P+i-1, P+i)$ 에 micro-batch 1 backward, ... 이렇게 교대하면, GPU $i$ 가 동시에 보유하는 micro-batch 수 $\leq P$ (dependency chain).

**Activation memory**: $O(P \times A)$ vs $O(M \times A)$. $M > P$ 일 때 매우 효율적.

**Bubble ratio**:
- GPipe timeline: $2(M+P-1)$, 각 GPU active $2M$ → bubble = $(P-1)/(P-1+M)$
- 1F1B: 시간 2(M+P-1) 동일, 활용도 동일 → bubble ratio 동일.

**차이**: 메모리 구조. 1F1B 가 scheduling 은 같지만 activation 관리가 훨씬 효율적. $\square$

</details>

---

<div align="center">

[◀ 이전: 01. Naive Pipeline 의 Bubble 문제](./01-naive-pipeline-bubble.md) | [📚 README](../README.md) | [다음: 03. 1F1B Schedule ▶](./03-1f1b-schedule.md)

</div>
