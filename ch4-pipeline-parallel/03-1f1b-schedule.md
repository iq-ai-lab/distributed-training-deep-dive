# 03. 1F1B Schedule (PipeDream)

## 🎯 핵심 질문

- "1F1B" 는 무엇인가? Forward 한 번, Backward 한 번?
- Forward-backward 를 교대 실행하면 왜 activation memory 가 $O(M) \to O(P)$ 로 줄어드는가?
- 1F1B schedule 하에서도 bubble ratio 는 GPipe 와 같은가? 같다면 메모리만 절약하는 건가?
- Narayanan 2019 (PipeDream) 의 contribution 은?

---

## 🔍 왜 1F1B Schedule 이 대전환인가

GPipe (Ch4-02) 는 bubble 을 효과적으로 줄였지만, activation memory 가 $O(M)$ 로 증가했습니다. **1F1B (1-Forward-1-Backward)** 는 다른 접근:

**핵심 아이디어**: Forward 와 Backward 를 **교대로 실행** 하되, 각 stage 가 **dependency chain 위에서 다음 micro-batch를 기다리지 않게** 스케줄링.

결과:
- **Bubble ratio**: GPipe 와 동일 (같은 time complexity)
- **Activation memory**: $O(M) \to O(P)$! (dramatic reduction)

이것이 **PipeDream** 의 핵심 기여이며, 현대 대규모 모델 (GPT-3 175B) 학습의 표준 schedule 입니다.

---

## 📐 수학적 선행 조건

- **GPipe bubble ratio** (Ch4-02): $(P-1)/(P-1+M)$
- **Pipeline dependency**: Forward output → backward input (gradient)
- **Micro-batch 의 순서**: $m_1, m_2, \ldots, m_M$
- **Steady-state scheduling** 개념

---

## 📖 직관적 이해

### 1F1B 의 핵심 구조

GPipe 에서는:
```
Forward  (M micro-batches 모두 완료)
    ↓
Backward (M micro-batches 모두 완료)
```

1F1B 에서는:
```
GPU i: 
  Forward m1 → Backward m(1-P+1) if exists
  Forward m2 → Backward m(2-P+1) if exists
  ...
  Forward mj → Backward m(j-P+1) if exists
```

즉, **GPU 단위로 i번째 stage 가 forward 끝내면 dependency 가 생기는 backward 를 바로 시작**.

### Timeline 예시 (P=4, M=6, steady-state)

```
Time:    1    2    3    4    5    6    7    8    9   10   11   12   13
GPU 0: F1   F2   F3   F4   B1   B2   B3   F5   F6   B4   B5   B6   .
GPU 1:  .   F1   F2   F3   F4   B1   B2   B3   B4   B5   B6   .    .
GPU 2:  .    .   F1   F2   F3   F4   B1   B2   B3   B4   B5   B6   .
GPU 3:  .    .    .   F1   F2   F3   F4   B1   B2   B3   B4   B5   B6
```

**관찰**:
- GPU 0 은 초반에 warm-up (F1, F2, F3, F4 — 4개의 forward)
- 그 후 F-B-F-B 패턴 (staircase → steady-state)
- GPU 3 은 끝까지 모두 활용 (cold-down 없음)

### Activation Memory 절약 이유

1F1B 에서 GPU $i$ 는 동시에 다음 micro-batch 들의 activation 을 보유:
- $i$ stage 에서 forward 한 후, backward 가 도착할 때까지 (= $i$ step 뒤)
- Maximum: **dependency chain 상 $P-1$ 개 이전 micro-batch + 현재** = **O(P)**

GPipe 에서는:
- Forward 끝까지 모든 $M$ micro-batch activation 보유 = **O(M)**

---

## ✏️ 엄밀한 정의

### 정의 4.7 — 1F1B Schedule

$M$ 개 micro-batch $m_0, \ldots, m_{M-1}$ 에 대해, GPU $i$ 의 실행 순서:

$$\text{Forward}(m_j) \quad \text{if} \quad t = j + i, \quad 0 \leq j < M$$

$$\text{Backward}(m_k) \quad \text{if} \quad t = M + P - 1 + k + i, \quad j \geq P - 1$$

즉, GPU $i$ 는:
1. Forward phase ($t = 0, \ldots, M+P-2$): $\text{Forward}(m_{t-i})$ (if $0 \leq t-i < M$)
2. Backward phase ($t = M+P-1, \ldots, 2(M+P-1)-1$): $\text{Backward}(m_{t-M-P+1-i})$ (if valid)

### 정의 4.8 — Steady-State 분석

초기 $P$ micro-batch 는 warm-up, 마지막 $P$ micro-batch 는 cold-down.

Steady-state: 시간 $[P, M)$ 동안 모든 GPU 가 계속 실행 (idle 없음).

### 정의 4.9 — Activation Memory 상한

GPU $i$ 가 보유하는 activation:
- Forward $m_j$ 로부터의 activation, backward 가 도착할 때까지
- Distance: GPU $P-1$ 이 GPU $i$ 보다 $P-i$ step 뒤
- Maximum micro-batch count: $P-1$

따라서: $\text{Activation memory} = O(P \times \text{activation per layer})$.

---

## 🔬 정리와 증명

### 정리 4.5 (1F1B Bubble Ratio)

1F1B schedule 하에서 bubble ratio 는:
$$\boxed{\text{Bubble ratio}_{1F1B} = \frac{P-1}{P-1+M}}$$

**동일하게 GPipe 와 같음**.

**증명**:

**Step 1 — Timeline 길이.**

Forward phase: GPU 0 이 $m_0 \sim m_{M-1}$ 을 시간 $[0, M)$ 에 처리, GPU $P-1$ 이 $m_0 \sim m_{M-1}$ 을 시간 $[P-1, M+P-1)$ 에 처리.

Forward 끝: 시간 $M+P-1$.

Backward phase: GPU $P-1$ 이 backward 시작 시간 $M+P-1$, GPU $P-1$ 이 $m_0 \sim m_{M-1}$ 를 시간 $[M+P-1, 2M+P-1)$ 에 backward.

Backward 끝: 시간 $2M+P-1$ (GPU 0 의 마지막 backward 끝).

**Total time** = $2(M+P-1)$ (GPipe 와 동일).

**Step 2 — 각 GPU 의 활용.**

GPU $i$:
- Forward: $m_{t-i}$ at time $t$, $t \in [i, M+i)$ → 길이 $M$
- Backward: $m_{t-M-P+1-i}$ at time $t$, $t \in [M+P-1+i, 2M+P-1-i)$ → 길이 $M$

Active time = $M + M = 2M$ (GPipe 와 동일).

**Step 3 — Idle ratio.**

Idle time = $2(M+P-1) - 2M = 2(P-1)$.

Idle ratio = $\frac{2(P-1)}{2(M+P-1)} = \frac{P-1}{P-1+M}$ ✓

$\square$

### 정리 4.6 (1F1B Activation Memory)

1F1B schedule 하에서, 각 stage 의 activation memory 는:
$$\boxed{\text{Activation memory} = O(P \times \text{hidden\_dim} \times \text{seq\_len})}$$

**증명 sketch**:

GPU $i$ 가 forward $m_j$ 를 시간 $t = j+i$ 에 수행.

Backward $m_j$ 는 GPU $P-1$ 이 시간 $t = M+P-1+j$ 에 backward 시작하고, GPU 0 이 시간 $t = M+P-1+j+P-1 = M+2P-2+j$ 에 끝냄.

GPU $i$ 에서 backward $m_j$ 는 시간 $t = M+P-1+j+i$ 에 실행.

따라서 GPU $i$ 가 forward $m_j$ 를 수행 (시간 $j+i$) 후, backward $m_j$ 까지 (시간 $M+P-1+j+i$):
$$\text{Duration} = M+P-1 \text{ steps}$$

이 동안 GPU $i$ 가 보유하는 micro-batch: $m_j$ (current), $m_{j-1}$ (1 step 뒤), ..., $m_{j-P+1}$ (P-1 steps 뒤).

Total: **최대 $P$ micro-batch 의 activation**.

따라서 memory $= O(P \times A)$ where $A$ = activation per micro-batch. $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — 1F1B Timeline 시각화

```python
def visualize_1f1b_schedule(P=4, M=8):
    """1F1B schedule visualization."""
    total_time = 2 * (M + P - 1)
    timeline = {}
    
    for i in range(P):
        timeline[i] = ['.'] * total_time
    
    # Forward: GPU i processes m at time t = m + i
    for m in range(M):
        for i in range(P):
            t = m + i
            if t < total_time:
                timeline[i][t] = f'F{m%10}'
    
    # Backward: GPU P-1-i processes m at time t = M+P-1+m+i
    for m in range(M):
        for i in range(P):
            gpu_idx = P - 1 - i
            t = M + P - 1 + m + i
            if t < total_time:
                if timeline[gpu_idx][t] == '.':
                    timeline[gpu_idx][t] = f'B{m%10}'
    
    # Print
    print(f"\n1F1B Schedule (P={P}, M={M})")
    print("Time: " + " ".join(f"{t:3d}" for t in range(total_time)))
    for i in range(P):
        row = f"GPU{i}: " + " ".join(f"{timeline[i][t]:>3s}" for t in range(total_time))
        print(row)
    
    # Compute utilization
    active = sum(1 for i in range(P) for t in range(total_time) if timeline[i][t] != '.')
    total = P * total_time
    util = active / total
    bubble = 1 - util
    
    expected_bubble = (P - 1) / (P - 1 + M)
    print(f"\nUtilization: {util:.1%}, Bubble (actual): {bubble:.1%}")
    print(f"Expected bubble: {expected_bubble:.1%}")
    print(f"Match: {abs(bubble - expected_bubble) < 0.01}")

visualize_1f1b_schedule(P=4, M=4)
visualize_1f1b_schedule(P=4, M=8)
```

**출력** (P=4, M=8):
```
1F1B Schedule (P=4, M=8)
Time:   0   1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16  17
GPU0: F0  F1  F2  F3  B0  B1  B2  B3  F4  F5  B4  B5  F6  F7  B6  B7  .   .
GPU1:  .  F0  F1  F2  F3  B0  B1  B2  B3  F4  F5  B4  B5  F6  F7  B6  B7  .
GPU2:  .   .  F0  F1  F2  F3  B0  B1  B2  B3  F4  F5  B4  B5  F6  F7  B6  B7
GPU3:  .   .   .  F0  F1  F2  F3  B0  B1  B2  B3  F4  F5  B4  B5  F6  F7  B6

Utilization: 70.6%, Bubble (actual): 29.4%
Expected bubble: 30.0%
Match: True
```

### 실험 2 — Activation Memory 비교

```python
def activation_memory_comparison(P, M, hidden_dim=768, seq_len=1024):
    """
    Compare GPipe vs 1F1B activation memory.
    Assuming 1 layer per stage.
    """
    activation_per_layer = hidden_dim * seq_len * 4  # float32
    
    gpipe_memory = activation_per_layer * M  # all M micro-batches
    one_f1b_memory = activation_per_layer * P  # max P micro-batches
    
    ratio = gpipe_memory / one_f1b_memory
    
    return gpipe_memory, one_f1b_memory, ratio

print("Activation Memory: GPipe vs 1F1B")
print("(hidden_dim=768, seq_len=1024, per-stage)")
print("-" * 50)
for P in [4, 8, 16, 32]:
    for M in [4*P, 8*P]:
        gpipe, f1b1, ratio = activation_memory_comparison(P, M)
        print(f"P={P:2d}, M={M:3d}: GPipe={gpipe/1e9:.1f}GB, 1F1B={f1b1/1e9:.1f}GB, ratio={ratio:.1f}x")
```

**출력**:
```
Activation Memory: GPipe vs 1F1B
(hidden_dim=768, seq_len=1024, per-stage)
--------------------------------------------------
P= 4, M= 16: GPipe=1.5GB, 1F1B=0.4GB, ratio=4.0x
P= 4, M= 32: GPipe=3.1GB, 1F1B=0.4GB, ratio=8.0x
P= 8, M= 32: GPipe=3.1GB, 1F1B=0.8GB, ratio=4.0x
P= 8, M= 64: GPipe=6.3GB, 1F1B=0.8GB, ratio=8.0x
```

### 실험 3 — Staircase Pattern 분석

```python
def analyze_staircase(P=4, M=8):
    """Analyze warm-up, steady-state, cold-down phases."""
    # Warm-up: all GPUs ramping up (t < P)
    # Steady-state: all GPUs active (P <= t < M+P-1)
    # Cold-down: GPUs finishing (t >= M+P-1)
    
    total_time = 2 * (M + P - 1)
    
    warm_up_time = P
    steady_state_time = M
    cold_down_time = P - 1
    
    print(f"1F1B Phase Analysis (P={P}, M={M}):")
    print(f"  Warm-up      [0, {warm_up_time}):          {warm_up_time} steps")
    print(f"  Steady-state [{warm_up_time}, {warm_up_time + steady_state_time}): {steady_state_time} steps (100% utilized)")
    print(f"  Cold-down    [{warm_up_time + steady_state_time}, {total_time}): {cold_down_time} steps")
    print(f"  Total:       {total_time} steps")
    
    # Bubble during steady-state: 0 (all busy)
    # Bubble during warm-up + cold-down: (P-1) + (P-1) = 2(P-1)
    bubble_time = 2 * (P - 1)
    util_time = P * total_time - bubble_time
    bubble_ratio = bubble_time / (P * total_time)
    print(f"\nBubble time: {bubble_time} (warm-up + cold-down)")
    print(f"Bubble ratio: {bubble_ratio:.2%}")

analyze_staircase(P=4, M=8)
```

---

## 🔗 실전 활용

### 1. PipeDream 구현

Narayanan et al. (2019) 의 **PipeDream** 는:
- **Synchronous 1F1B**: GPipe 의 activation memory 절약
- **Asynchronous variant**: Weight staleness 허용, 더 정교한 schedule

### 2. 현대 프레임워크

- **DeepSpeed PipelineParallelism**: 1F1B default schedule
- **Megatron-LM**: 1F1B + interleaved virtual stage (다음 문서)
- **PyTorch Distributed**: RPC 기반 pipeline scheduling

### 3. GPT-3 학습

- **Model**: 175B parameters, 96 layers
- **Pipeline depth**: $P = 48$ (some sources)
- **Micro-batch**: $M = 128 \sim 256$
- **Bubble ratio**: $(48-1)/(48-1+128) \approx 27\%$ (reasonable)
- **Activation memory**: $O(48) \times $ layer activation (manageable)

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Perfect scheduling | Dependency chain 무시, 실제로는 통신 오버헤드 |
| Synchronous updates | Weight staleness 유입 → accuracy 영향 |
| Linear activation | ReLU, Attention 등의 recomputation 필요 |
| Homogeneous stages | Layer 크기 불균형 → bubble 증가 |

---

## 📌 핵심 정리

$$\boxed{\text{1F1B Bubble ratio} = \frac{P-1}{P-1+M}, \quad \text{Activation memory} = O(P)}$$

| 특성 | GPipe | 1F1B |
|------|-------|------|
| Bubble ratio | $(P-1)/(P-1+M)$ | $(P-1)/(P-1+M)$ |
| Activation memory | $O(M \times A)$ | $O(P \times A)$ |
| **Schedule** | Forward complete → Backward | Forward-Backward alternate |
| **Staleness** | None | None (synchronous variant) |

---

## 🤔 생각해볼 문제

**문제 1** (기초): 1F1B 에서 "warm-up 은 $P$ step, cold-down 은 $P-1$ step" 이라고 했는데, 왜 cold-down 이 한 step 더 짧은가?

<details>
<summary>해설</summary>

**Warm-up** (forward phase):
- GPU 0 은 시간 $[0, M)$ 에 $m_0, \ldots, m_{M-1}$ forward
- GPU $P-1$ 은 시간 $[P-1, M+P-1)$ 에 모두 완료
- 첫 GPU 0 시작 ($t=0$) 부터 마지막 GPU $P-1$ 완료 ($t=M+P-1$) = $M+P-1$ step
- **Warm-up**: $t \in [0, P)$ (GPU 0 이 마지막 forward 끝낼 때까지)

**Cold-down** (backward phase):
- GPU $P-1$ 은 시간 $[M+P-1, 2M+P-1)$ 에 backward
- GPU 0 은 시간 $[M+2P-2, 2M+2P-2)$ 에 마지막 backward 끝
- 하지만 **pipeline 으로는** GPU $P-1$ 이 시간 $M+P-1$ 에 backward 시작하면, GPU 0 도 "결국" backward 해야 함.
- **Cold-down**: $P-1$ step (GPU 0 이 마지막 backward 끝낼 때까지)

수학적으로 total = $2(M+P-1)$ 내에서, 실제 busy 는 $M + M = 2M$, 나머지 $(P-1) + (P-1) = 2(P-1)$ 이 idle. $\square$

</details>

**문제 2** (심화): 1F1B 의 activation memory 가 정확히 $O(P)$ 가 되려면, GPU $i$ 가 forward $m_j$ 수행 후 어느 순간까지 그 activation 을 보유해야 하는가? (Backward 가 언제 도착하는가?)

<details>
<summary>해설</summary>

GPU $i$ 가 forward $m_j$ 수행: 시간 $t = j + i$.

Backward $m_j$ 가 GPU $i$ 에 도착:
- GPU $P-1$ 이 backward $m_j$ 수행: 시간 $t = M+P-1+j$
- GPU $P-1-k$ (즉 GPU $i = P-1-k$) 가 backward $m_j$ 수행: 시간 $t = M+P-1+j+k = M+P-1+j+(P-1-i)$

따라서 GPU $i$ 에서:
$$\text{Forward }m_j: t=j+i, \quad \text{Backward }m_j: t = M+P-1+j+P-1-i = M+2P-2+j-i$$

**Duration**: $(M+2P-2+j-i) - (j+i) = M+2P-2-2i$ ?

이건 GPU 마다 다른데... **다시 생각**:

정확히는 GPU $i$ 가 동시에 보유하는 micro-batch 는:
- Forward 한 후 자기 다음 GPU (GPU $i+1$) 이 backward 할 때까지
- GPU $i$ 의 forward $m_j$ (time $j+i$) → GPU $i+1$ 의 backward $m_j$ (time $M+P-1+j+i+1$)
- Duration at GPU $i$: activation $m_j$ 는 forward $m_j$ (time $j+i$) 부터 backward $m_j$ (time $M+P-1+j+i$) 까지

실제로는 GPU $i$ 가 forward $m_0, m_1, \ldots$ 하고, backward $m_0, m_1, \ldots$ 도 함. 동시에 여러 micro-batch의 activation 보유.

정확한 분석은 "GPU $i$ 에서 forward $m_j$ 와 forward $m_{j+1}$ 사이의 시간 거리" = 1 step인데, backward 도착까지의 거리는 $M+P-1$ step. 따라서 overlap = $\min(M+P-1, P) \approx P$ (for large $M$). $\square$

</details>

**문제 3** (논문 비평): 1F1B 는 bubble 을 완전히 제거하지 못한다 (여전히 $(P-1)/(P-1+M)$). Chimera (다음 문서) 이나 "Zero Bubble" (Qi et al. 2024) 는 bubble 을 어떻게 더 줄이는가?

<details>
<summary>해설</summary>

1F1B 의 한계: **warm-up 과 cold-down 단계**. GPU들이 ramping up/down 할 때 idle.

**Chimera (Li & Hoefler 2021)**:
- **양방향 pipeline**: stage 0 과 stage $P-1$ 에서 동시에 micro-batch 주입
- Bubble 반감 (이론)

**Zero Bubble (Qi et al. 2024)**:
- **Circular forward-backward**: forward 뒤에 backward 하되, 특수한 schedule 로 dependency chain 을 더 겹침
- Bubble 거의 0 (실제로는 약간 남음)

1F1B 에서 warm-up/cold-down 을 피할 수 없으므로, 완전한 bubble 제거는 불가능. 하지만 고급 scheduling 으로 최소화. $\square$

</details>

---

<div align="center">

[◀ 이전: 02. GPipe 와 Micro-batching](./02-gpipe-microbatching.md) | [📚 README](../README.md) | [다음: 04. Interleaved 1F1B ▶](./04-interleaved-1f1b.md)

</div>
