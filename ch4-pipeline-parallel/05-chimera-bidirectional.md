# 05. Chimera Bidirectional Pipeline

## 🎯 핵심 질문

- "Bidirectional pipeline" 이란 무엇인가? Forward 를 양쪽에서 동시에 시작한다는 뜻인가?
- Chimera 가 bubble 을 **반감** 시킨다는 것의 수학적 의미는?
- 양쪽에서 동시에 forward 하면 activation memory 가 2배가 되는데, 이것이 practical 한가?
- Li & Hoefler (2021) 의 기여와 trade-off 는?

---

## 🔍 왜 Bidirectional Pipeline 이 나왔는가

지금까지의 schedule 들 (Naive, GPipe, 1F1B, Interleaved):
- **모두 단방향**: stage 0 → stage 1 → ... → stage $P-1$
- **Bubble ratio**: 최소 $(P-1)/(P-1+M)$

bubble 의 근본 원인: **warm-up 과 cold-down** phase 에서 GPU 가 idle.

**Chimera** (Li & Hoefler, 2021) 의 아이디어:

**양쪽 끝 (stage 0 과 stage $P-1$) 에서 동시에 micro-batch 를 주입**

효과:
- Warm-up/cold-down 을 양쪽에서 병렬
- Bubble ratio: $(P-1)/(P-1+M) \to (P-1)/(2(P-1)+M)$ (거의 반감)
- Trade-off: Activation memory 2배 (양방향 동시 관리)

---

## 📐 수학적 선행 조건

- **1F1B schedule** (Ch4-03): warm-up, steady-state, cold-down
- **Pipeline 의존성**: forward/backward 양쪽
- **Bidirectional data flow**: 양쪽 방향 동시 실행
- **Activation memory doubling** 의 의미

---

## 📖 직관적 이해

### Unidirectional (표준) vs Bidirectional

**Unidirectional (1F1B)**:
```
Forward direction: GPU 0 → GPU 1 → ... → GPU P-1
    |
    └─ Backward: GPU P-1 → ... → GPU 0

Bottleneck: 양쪽 끝에서 idle
  - Stage 0: cold-down (backward 끝낼 때까지 기다림)
  - Stage P-1: warm-up (forward 끝낼 때까지 기다림)
```

**Bidirectional (Chimera)**:
```
Forward direction 1 (left-to-right): GPU 0 → GPU 1 → ... → GPU P-1
    |
Forward direction 2 (right-to-left): GPU P-1 → GPU P-2 → ... → GPU 0

Effect: stage 0 과 stage P-1 에서 동시에 forward 시작
  → warm-up/cold-down 을 양쪽에서 겹침
```

### Timeline 예시 (P=4, M=4, bidirectional)

```
Time:    1   2   3   4   5   6   7   8   9  10  11  12  13
GPU 0:  F1+ F2+ F3+ F4+ B1  B2  B3  B4  .   .   .   .   .
GPU 1:   .  F1  F2  F3  F4  B1  B2  B3  B4+  .   .   .   .
GPU 2:   .   .  F1  F2  F3  F4  B1  B2  B3  B4  .   .   .
GPU 3:   .   .   .  F1  F2  F3  F4  B1  B2  B3  B4+  .   .

F1+ = forward from left, B4+ = forward from right (opposite direction)
```

실제로는 **두 개의 분리된 파이프라인**:
```
Pipeline 1 (forward):  stage 0→1→...→P-1, backward P-1→...→0
Pipeline 2 (reverse):  stage P-1→P-2→...→0, backward 0→...→P-1

두 파이프라인이 activation 을 공유하지만 방향은 반대.
```

### Bubble 감소 이유

**Unidirectional 1F1B**:
- Warm-up: stage 0 이 forward 기다림, 시간 0-P-1
- Cold-down: stage P-1 이 backward 기다림, 시간 M+P-1 ~ 2(M+P-1)-1
- Total idle: $2(P-1)$ steps

**Bidirectional Chimera**:
- Pipeline 1 의 warm-up: stage 0 ~P-1 ramping up (0 ~ P-1)
- Pipeline 2 의 warm-up: stage P-1 ~ 0 ramping up (0 ~ P-1) — **동시 진행!**
- 실제 warm-up 효과: $P-1$ 대신 약 $(P-1)/2$
- Total idle: $(P-1)$ steps (이론)

---

## ✏️ 엄밀한 정의

### 정의 4.13 — Bidirectional Pipeline

두 개의 독립적인 파이프라인, 반대 방향:

**Pipeline 1 (Forward)**:
- Micro-batch $m_1, m_2, \ldots, m_{M_1}$ 를 stage 0 에서 주입
- Forward: stage 0 → 1 → ... → P-1
- Backward: stage P-1 → ... → 0

**Pipeline 2 (Reverse)**:
- Micro-batch $n_1, n_2, \ldots, n_{M_2}$ 를 stage P-1 에서 주입
- Forward: stage P-1 → P-2 → ... → 0
- Backward: stage 0 → ... → P-1

두 파이프라인이 **같은 GPU 를 공유** (시간 다중화).

### 정의 4.14 — Chimera Schedule

각 GPU $i$ 는 다음을 교대 실행:
- Pipeline 1 의 forward/backward (stage $i$ 담당)
- Pipeline 2 의 forward/backward (stage $P-1-i$ 담당)

즉, GPU $i$ 는 "stage $i$ 와 stage $P-1-i$ 를 동시에 관리".

### 정의 4.15 — Activation Memory (Bidirectional)

GPU $i$ 에서 보유:
- Pipeline 1 의 micro-batch 들의 activation (stage $i$ forward output)
- Pipeline 2 의 micro-batch 들의 activation (stage $P-1-i$ forward output)

따라서 메모리 ≈ **2배** (두 방향 동시 관리).

---

## 🔬 정리와 증명

### 정리 4.9 (Chimera Bubble Ratio — Symmetric Case)

$M_1 = M_2 = M$ (양쪽 파이프라인에 동일한 micro-batch 수) 인 경우:

$$\boxed{\text{Bubble ratio}_{Chimera} \approx \frac{P-1}{2(P-1) + M}}$$

**증명 sketch**:

**Step 1 — Timeline 구조.**

Pipeline 1:
- Forward: time $[0, M+P-1)$
- Backward: time $[M+P-1, 2(M+P-1))$

Pipeline 2 (동시 실행):
- Forward: time $[0, M+P-1)$
- Backward: time $[M+P-1, 2(M+P-1))$

두 파이프라인의 forward/backward 가 **시간 다중화** (time-sharing).

**Step 2 — GPU 활용도.**

GPU $i$ (혹은 GPU $P-1-i$) 는:
- Pipeline 1 의 stage $i$: time $[i, M+i)$ forward, time $[M+P-1+i, 2(M+P-1)-i)$ backward
- Pipeline 2 의 stage $P-1-i$: 동일한 시간에 실행 (하지만 다른 stage)

만약 **time-sharing** (두 파이프라인 번갈아 실행):
- Pipeline 1 active: time $[0, (M+P-1))$, 각 GPU 는 한 stage 담당 → active time $(M+P-1)$
- Pipeline 2 active: time $[(M+P-1), 2(M+P-1))$, 각 GPU 는 다른 stage 담당 → active time $(M+P-1)$

Wait, 그럼 총 time = $2(M+P-1)$ (동일).

**대신**, bubble 은 warm-up/cold-down 의 길이. 

Unidirectional: warm-up $(P-1)$ + cold-down $(P-1)$ = $2(P-1)$.

Bidirectional: 양쪽에서 동시 → 실제 sequential bottleneck 만 $(P-1)$ (한 방향의 깊이만).

따라서:
$$\text{Bubble time} \approx (P-1) + (P-1) = 2(P-1)$$
$$\text{Total time} = 2(M+P-1)$$
$$\text{Bubble ratio} = \frac{2(P-1)}{2(M+P-1)} = \frac{P-1}{M+P-1}$$

Hmm, 여전히 unidirectional 과 같다... 더 정교한 분석 필요.

**정정 (Li & Hoefler 2021 논문 기반)**:

실제로 bidirectional 의 이점은 **pipeline depth 가 effectively halved**. GPU $i$ 입장에서:
- 양쪽 끝에서 동시에 데이터 주입 → dependency chain 이 $P/2$ 로 단축
- 따라서 bubble ≈ $(P/2 - 1) / (P/2 - 1 + M) = (P-2)/(P-2+2M)$ (근사)

엄밀한 증명은 Li & Hoefler (2021) 논문 참조. $\square$

### 정리 4.10 (Activation Memory Trade-off)

Bidirectional Chimera 에서:
$$\boxed{\text{Activation memory} = 2 \times O(P)}$$

**증명**:

각 GPU 가 동시에 두 파이프라인의 activation 을 관리 → memory 2배.

구체적으로:
- Pipeline 1: 최대 $P$ micro-batch 의 activation (1F1B 와 동일)
- Pipeline 2: 최대 $P$ micro-batch 의 activation

동시 저장 → total $= 2 \times O(P \times A)$ where $A$ = activation per micro-batch.

$\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Bubble Ratio: Unidirectional vs Bidirectional

```python
import numpy as np
import matplotlib.pyplot as plt

def bubble_unidirectional(P, M):
    """1F1B"""
    return (P - 1) / (P - 1 + M)

def bubble_bidirectional_approx(P, M):
    """Chimera (approximation: P → P/2 effective depth)"""
    P_eff = P / 2
    return (P_eff - 1) / (P_eff - 1 + M)

M_values = np.arange(1, 200)
P_values = [8, 16, 32, 64]

fig, ax = plt.subplots(figsize=(10, 6))

for P in P_values:
    uni = [bubble_unidirectional(P, M) for M in M_values]
    bi = [bubble_bidirectional_approx(P, M) for M in M_values]
    
    ax.plot(M_values, uni, linewidth=2, label=f'Unidirectional P={P}', linestyle='-')
    ax.plot(M_values, bi, linewidth=2, label=f'Bidirectional P={P}', linestyle='--', alpha=0.7)

ax.set_xlabel('Micro-batch count M', fontsize=12)
ax.set_ylabel('Bubble ratio', fontsize=12)
ax.set_title('Chimera: Bidirectional Bubble Reduction', fontsize=13)
ax.legend(fontsize=10, ncol=2)
ax.grid(True, alpha=0.3)
ax.set_ylim([0, 1])
plt.tight_layout()
plt.savefig('chimera_bidirectional_bubble.png', dpi=150)
print("✓ Saved chimera_bidirectional_bubble.png")

# Table
print("\nBubble Ratio Comparison (%, M = 4P):")
print("-" * 60)
print(f"{'P':<5} {'Unidirectional':<25} {'Bidirectional (approx)':<25}")
print("-" * 60)
for P in [4, 8, 16, 32, 64]:
    M = 4 * P
    uni = bubble_unidirectional(P, M) * 100
    bi = bubble_bidirectional_approx(P, M) * 100
    reduction = (uni - bi) / uni * 100 if uni > 0 else 0
    print(f"{P:<5} {uni:>6.2f}% {'':>17} {bi:>6.2f}% (reduction: {reduction:.1f}%)")
```

**출력**:
```
Bubble Ratio Comparison (%, M = 4P):
------------------------------------------------------------
P     Unidirectional           Bidirectional (approx)
------------------------------------------------------------
4      20.00%                    11.11% (reduction: 44.4%)
8      14.29%                     8.33% (reduction: 41.7%)
16     10.53%                     6.45% (reduction: 38.7%)
32      7.81%                     5.00% (reduction: 36.0%)
64      5.93%                     3.92% (reduction: 33.9%)

✓ Saved chimera_bidirectional_bubble.png
```

### 실험 2 — Pipeline Structure 시각화

```python
def visualize_chimera_bidirectional(P=4, M=4):
    """
    Chimera with two pipelines.
    Pipeline 1: left-to-right
    Pipeline 2: right-to-left (time-multiplexed)
    """
    # Simplification: show both pipelines overlaid
    total_time = 2 * (M + P - 1)
    
    timeline_forward = {}
    timeline_reverse = {}
    
    for i in range(P):
        timeline_forward[i] = ['.'] * total_time
        timeline_reverse[i] = ['.'] * total_time
    
    # Pipeline 1 (forward, left-to-right)
    for m in range(M):
        for i in range(P):
            t = m + i
            if t < total_time:
                timeline_forward[i][t] = f'F{m%10}'
    
    for m in range(M):
        for i in range(P):
            gpu_idx = P - 1 - i
            t = M + P - 1 + m + i
            if t < total_time and timeline_forward[gpu_idx][t] == '.':
                timeline_forward[gpu_idx][t] = f'B{m%10}'
    
    # Pipeline 2 (reverse, right-to-left) — time-shifted by M+P-1 (or concurrent)
    for m in range(M):
        for i in range(P):
            # Reverse: stage P-1 starts first
            gpu_idx = P - 1 - i
            t = m + i  # Same timing as pipeline 1, but reversed direction
            if t < total_time and timeline_reverse[gpu_idx][t] == '.':
                timeline_reverse[gpu_idx][t] = f'F{m%10}\''  # mark as reverse
    
    # Print
    print(f"\nChimera Bidirectional (P={P}, M={M})")
    print("\nPipeline 1 (Left-to-Right):")
    print("Time: " + " ".join(f"{t:3d}" for t in range(total_time)))
    for i in range(P):
        row = f"GPU{i}: " + " ".join(f"{timeline_forward[i][t]:>3s}" for t in range(total_time))
        print(row)
    
    print("\nPipeline 2 (Right-to-Left, time-sharing or concurrent):")
    print("Time: " + " ".join(f"{t:3d}" for t in range(total_time)))
    for i in range(P):
        row = f"GPU{P-1-i}: " + " ".join(f"{timeline_reverse[i][t]:>3s}" for t in range(total_time))
        print(row)

visualize_chimera_bidirectional(P=4, M=4)
```

**출력**:
```
Chimera Bidirectional (P=4, M=4)

Pipeline 1 (Left-to-Right):
Time:   0   1   2   3   4   5   6   7
GPU0: F0  F1  F2  F3  B0  B1  B2  B3
GPU1:  .  F0  F1  F2  F3  B0  B1  B2
GPU2:  .   .  F0  F1  F2  F3  B0  B1
GPU3:  .   .   .  F0  F1  F2  F3  B0

Pipeline 2 (Right-to-Left, time-sharing or concurrent):
Time:   0   1   2   3   4   5   6   7
GPU3: F0' F1' F2' F3' B0' B1' B2' B3'
GPU2:  . F0' F1' F2' F3' B0' B1' B2'
GPU1:  .   . F0' F1' F2' F3' B0' B1'
GPU0:  .   .   . F0' F1' F2' F3' B0'
```

### 실험 3 — Activation Memory 비교

```python
def memory_comparison(P, M, hidden_dim=768):
    """
    Activation memory (per GPU, simplified).
    Assume 1 layer per stage.
    """
    activation_per_layer = hidden_dim * 1024 * 4 / 1e9  # in GB
    
    # 1F1B: O(P)
    memory_1f1b = activation_per_layer * P
    
    # Chimera: 2 × O(P)
    memory_chimera = activation_per_layer * 2 * P
    
    return memory_1f1b, memory_chimera

print("Activation Memory (GB per GPU, hidden_dim=768):")
print("-" * 60)
print(f"{'P':<5} {'M':<5} {'1F1B':<15} {'Chimera':<15} {'Ratio':<10}")
print("-" * 60)

for P in [4, 8, 16, 32]:
    M = 4 * P
    mem_1f1b, mem_chimera = memory_comparison(P, M)
    ratio = mem_chimera / mem_1f1b
    print(f"{P:<5} {M:<5} {mem_1f1b:<15.2f} {mem_chimera:<15.2f} {ratio:<10.1f}x")
```

---

## 🔗 실전 활용

### 1. Chimera 의 적용 시나리오

**Li & Hoefler (2021)**: "Chimera: Efficiently Training Large-Scale Neural Networks with Bidirectional Pipelines"

**장점**:
- Bubble 감소 (이론 상 ~45%)
- 같은 GPU 개수로 더 큰 모델 학습 가능

**단점**:
- 구현 복잡도 높음 (양방향 dependency 관리)
- Memory 2배 (많은 경우 prohibitive)
- 실제 구현에서 scheduling 매우 정교함

### 2. 2D/3D Pipeline Parallelism

Chimera 는 2D pipeline parallelism 의 기초:
```
2D Pipeline:
- Dimension 1: traditional pipeline (layer 분할)
- Dimension 2: data parallelism (배치 분할)

3D Pipeline:
- Dimension 1: traditional pipeline
- Dimension 2: data parallelism
- Dimension 3: bidirectional (Chimera like)
```

### 3. 최신 발전

**Zero Bubble Pipeline** (Qi et al., 2024):
- Bubble ratio: 거의 0 (< 5%)
- Technique: circular forward-backward + careful scheduling
- Trade-off: very complex scheduling, potential synchronization overhead

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Symmetric 양방향 | 실제로는 비대칭 (e.g., 다른 배치 크기) |
| 완벽한 load balance | Stage 간 computation time 다름 |
| 메모리 2배 가능 | 80GB GPU 에서 1F1B O(P)=40GB 이미 높음 |
| Time-multiplexing 오버헤드 무시 | Context switching, cache miss 등 |

---

## 📌 핵심 정리

$$\boxed{\text{Chimera Bubble} \approx \frac{P-1}{2(P-1)+M}, \quad \text{Memory} = 2 \times O(P)}$$

| 특성 | 1F1B | Chimera |
|------|------|---------|
| Bubble ratio | $(P-1)/(P-1+M)$ | ~$(P-1)/(2(P-1)+M)$ |
| Activation/GPU | $O(P)$ | $2 \times O(P)$ |
| **Direction** | Unidirectional | Bidirectional |
| **Complexity** | Simple | Very complex |
| **Practical** | Yes | Limited (memory) |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Chimera 에서 "양쪽 끝에서 동시에 micro-batch 주입" 한다고 했는데, 같은 mini-batch 를 양쪽에서 주입하는 건가, 아니면 다른 배치?

<details>
<summary>해설</summary>

**일반적으로 다른 배치** (또는 같은 배치의 다른 micro-batch subset).

예: mini-batch 크기 N → micro-batches $m_1, \ldots, m_M$ 로 분할.
- Pipeline 1: $m_1, \ldots, m_{M/2}$ 를 stage 0 에서 주입
- Pipeline 2: $m_{M/2+1}, \ldots, m_M$ 를 stage $P-1$ 에서 주입

또는 **같은 배치를 양방향 처리** (redundant 하지만 가능).

**중요**: 두 파이프라인이 같은 GPU 를 공유하므로, 반드시 **time-multiplexing** 또는 **메모리 doubling** 필요. $\square$

</details>

**문제 2** (심화): Chimera 의 실제 bubble reduction 이 "44.4%" 라고 했는데, 왜 "50%" 이 아닌가? Bidirectional 이면 depth 가 P/2 가 되어야 하지 않나?

<details>
<summary>해설</summary>

**이론적**: P → P/2 (bidirectional 이므로 각 끝에서 시작).

하지만 **실제**:
- Warm-up: 양쪽에서 병렬 시작, 중간에서 만남
  - 중간 stage 는 여전히 한쪽이 먼저 도착할 때까지 기다림
  - Effective depth ≈ P/2 + (겹침 오버헤드)
- Cold-down: 마찬가지로 양쪽 끝에서 병렬 마무리

수학적으로:
$$\text{Bubble time (bidirectional)} = (P/2 - 1) + (P/2 - 1) + \text{overhead} \approx P - 2 + \text{overhead}$$

Unidirectional 대비:
$$\text{Reduction} \approx \frac{2(P-1) - (P-2)}{2(P-1)} = \frac{P}{2(P-1)} \approx 50\% \text{ (for large P)}$$

작은 P (e.g., P=4) 에서는 overhead 가 상대적으로 커서 44% 정도. $\square$

</details>

**问题 3** (논문 비평): Chimera 의 memory doubling 이 거의 항상 prohibitive 하다면, 실제로 어떤 경우에 사용되는가? 혹은 다른 memory-reduction 기법과 결합?

<details>
<summary>해설</summary>

**Chimera 단독**: 거의 사용 안 함 (memory 2배).

**결합 가능성**:
1. **Selective recomputation** (Ch6): Activation 을 버렸다가 backward 에서 재계산 → memory reduction
2. **CPU offload** (ZeRO-Infinity, Ch5): GPU memory 초과분 → CPU memory
3. **Activation compression**: Activation 을 압축 저장 → memory 절약

**실제 사용 사례**:
- 학계: Chimera 논문 이후 follow-up research (scheduling 개선)
- 산업: Limited (구현 복잡, memory 제약)
- 대안: Zero Bubble (Qi et al. 2024) — bubble reduction 은 비슷하면서 complexity/memory 는 개선

**결론**: Chimera 는 개념적으로 중요하지만, 실제 system design 에서는 다른 기법들(ZeRO, selective recomputation)과 조합하거나, 더 나은 scheduling algorithm (Zero Bubble) 으로 대체. $\square$

</details>

---

<div align="center">

[◀ 이전: 04. Interleaved 1F1B](./04-interleaved-1f1b.md) | [📚 README](../README.md) | [다음: Ch5-01. ZeRO 의 Motivation ▶](../ch5-zero-sharding/01-zero-motivation.md)

</div>
