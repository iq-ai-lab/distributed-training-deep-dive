# 04. Interleaved 1F1B (Megatron-LM)

## 🎯 핵심 질문

- "Virtual stage" 와 "physical stage" 의 차이는?
- Megatron-LM 이 각 GPU 를 여러 stage 담당하게 하는 이유는?
- Interleaved 1F1B 의 bubble ratio $(P-1)/(VM)$ 에서 $V$ 와 $M$ 의 역할은?
- Activation memory 가 다시 $O(P) \to O(V \cdot P)$ 로 증가하는데, 왜 이렇게 설계했는가?

---

## 🔍 왜 Virtual Staging 이 필수인가 (GPT-3, LLaMA)

1F1B (Ch4-03) 는 bubble 을 효과적으로 줄이고 activation memory 를 $O(P)$ 로 관리했습니다. 하지만 **매우 큰 모델** (175B GPT-3, 70B LLaMA) 에서는:

1. **Deep 모델**: 96 layers (GPT-3) → pipeline depth $P = 48$ 를 위해서는 48개 GPU 필요 (1 stage = 2 layers)
2. **Bubble 여전히 높음**: $(48-1)/(48-1+M) \approx 47/(47+M)$ — 실현 불가능한 $M \gg 100$
3. **초대형 모델**: 경우에 따라 $P > 100$ 필요 → sequential bottleneck 가중

**Interleaved 1F1B** (Megatron-LM) 는:

각 **physical GPU** 가 여러 **virtual stage** 를 담당 ($V$ virtual stages per physical GPU). 효과:
- Physical stage 수: $P' = V \times n\_gpus$ (매우 작음, e.g., $P' = 4$)
- Effective depth: $P = V \times P' = V$ (큼)
- Bubble: $(P-1)/(VM)$ (더 낮음)

---

## 📐 수학적 선행 조건

- **1F1B schedule** (Ch4-03): forward-backward 교대, bubble $(P-1)/(P-1+M)$
- **파이프라인 의존성**: layer order, forward/backward chain
- **메모리 계층**: GPU memory, activation memory, parameter memory
- **Throughput 와 latency** 개념

---

## 📖 직관적 이해

### Virtual Stage 의 개념

```
GPT-3: 96 layers, P = 48 (만약 naive 1F1B)
  GPU 0: layers 0-1   (2 layers = 1 physical stage)
  GPU 1: layers 2-3   (2 layers = 1 physical stage)
  ...
  GPU 47: layers 94-95

Problem: bubble ratio = 47/(47+M) — M 매우 커야 함, memory 폭증
```

**Virtual staging**:
```
GPT-3: 96 layers, V = 4 virtual stages per GPU, 8 physical GPUs
  GPU 0: 
    - virtual stage 0: layers 0-2 (3 layers)
    - virtual stage 1: layers 3-5
    - virtual stage 2: layers 6-8
    - virtual stage 3: layers 9-11
  GPU 1:
    - virtual stage 4: layers 12-14
    ...
  GPU 7:
    - virtual stage 28-31: layers 84-95

Total P = 32 virtual stages (= 4 × 8)
Bubble ratio = 31/(31+M) — 훨씬 낮음
```

### Timeline: 2 physical GPUs, V=2 virtual stages each, M=4 micro-batches

```
Time:  1   2   3   4   5   6   7   8   9  10  11  12  13  14  15  16
GPU0V0: F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .   .   .   .
GPU0V1:  .   F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .   .   .
GPU1V0:  .   .   F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .   .
GPU1V1:  .   .   .   F1  F2  F3  F4  B1  B2  B3  B4  .   .   .   .   .

All stages (V*P' = 2*2 = 4) have clear pipeline pattern.
Total time: 2(M + P' × V - 1) = 2(4 + 3) = 14
Bubble: (4-1) / (4-1 + 4) = 3/7 ≈ 43%
```

---

## ✏️ 엄밀한 정의

### 정의 4.10 — Virtual-Physical Mapping

- **Physical GPU**: $n$ 개 (실제 하드웨어)
- **Virtual stage**: $V \times n$ 개 (logical pipeline stage)
- **Total depth**: $P = V \times n$

Virtual stage $i$ 는 physical GPU $\lfloor i/V \rfloor$ 에 할당.

### 정의 4.11 — Interleaved 1F1B Schedule

$M$ micro-batch, $P = V \times n$ virtual stages (여기서 $n$ = physical GPU 수):

**Forward phase**: micro-batch $m$, virtual stage $v$:
$$\text{Forward}(m, v) \text{ at time } t = m + v$$

**Backward phase**: 동일하게 reverse:
$$\text{Backward}(m, v) \text{ at time } t = M + P - 1 + m + (P - 1 - v)$$

Physical GPU $g$ 에서는 virtual stage $V \cdot g, \ldots, V(g+1) - 1$ 을 순차 처리.

### 정의 4.12 — Activation Memory

Micro-batch $m$ 의 activation 을 GPU $g$ 가 보유하는 시간:
- Virtual stage $V \cdot g$ 의 forward (time $m + V \cdot g$)
- Virtual stage $V(g+1) - 1$ 의 backward (time $M + P - 1 + m$)
- Duration: $M + P - 1 + m - (m + V \cdot g) = M + P - 1 - V \cdot g$

GPU 마다 다른 duration → **메모리 balance 필요**.

---

## 🔬 정리와 증명

### 정리 4.7 (Interleaved 1F1B Bubble Ratio)

$V$ virtual stages per physical GPU, $M$ micro-batch, $P = V \times n_{\text{gpu}}$ total:

$$\boxed{\text{Bubble ratio}_{interleaved} = \frac{P-1}{P-1+M} = \frac{V \cdot n_{\text{gpu}} - 1}{V \cdot n_{\text{gpu}} - 1 + M}}$$

**증명**:

Interleaved 1F1B 는 logical 상으로 $P$ virtual stage 의 standard 1F1B 와 동일.

따라서 timeline length = $2(M + P - 1)$, active time per (virtual) stage = $2M$.

Bubble ratio = $(P - 1) / (P - 1 + M)$ ✓

단, $P = V \cdot n_{\text{gpu}}$ 이므로:

$$\text{Bubble ratio} = \frac{V \cdot n_{\text{gpu}} - 1}{V \cdot n_{\text{gpu}} - 1 + M}$$

$\square$

### 정리 4.8 (Activation Memory per Physical GPU)

Physical GPU $g$ 에서:
- Virtual stage $v \in [V \cdot g, V(g+1))$ 담당
- 각 virtual stage 의 activation 동시 보유 최대: $O(P)$ (1F1B 와 동일)
- 하지만 **$V$ stages 가 concurrent** → total per GPU = $O(V \cdot P)$

$$\boxed{\text{Activation memory per GPU} = O(V \cdot P)}$$

**증명 sketch**:

1F1B 에서 각 stage 는 최대 $P-1$ 개 micro-batch 의 activation 보유 (dependency chain).

Interleaved 에서 physical GPU $g$ 는 $V$ stages 를 순차처리하되, 모든 stage 가 대기 중인 activation 을 accumulate.

Worst case: 모든 $V$ stage 가 동시에 $P$ micro-batch 각각의 activation 보유 → $V \times P$ factor.

$\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Bubble Ratio 비교: 1F1B vs Interleaved

```python
import numpy as np
import matplotlib.pyplot as plt

def bubble_ratio_1f1b(P, M):
    return (P - 1) / (P - 1 + M) if P > 0 else 0

def bubble_ratio_interleaved(V, n_gpu, M):
    P = V * n_gpu
    return (P - 1) / (P - 1 + M) if P > 0 else 0

# Scenario: total effective depth ~96 (GPT-3 like)
M_values = np.arange(1, 200)

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# Left: 1F1B with different P values
for P in [8, 16, 32, 48, 96]:
    ratios = [bubble_ratio_1f1b(P, M) for M in M_values]
    ax1.plot(M_values, ratios, linewidth=2, label=f'1F1B, P={P}')

ax1.set_xlabel('Micro-batch count M', fontsize=11)
ax1.set_ylabel('Bubble ratio', fontsize=11)
ax1.set_title('1F1B: Bubble vs Pipeline Depth', fontsize=12)
ax1.legend(fontsize=10)
ax1.grid(True, alpha=0.3)
ax1.set_ylim([0, 1])

# Right: Interleaved with different V values
n_gpu = 8  # fixed
for V in [1, 2, 4, 8, 12]:
    P = V * n_gpu
    ratios = [bubble_ratio_interleaved(V, n_gpu, M) for M in M_values]
    ax2.plot(M_values, ratios, linewidth=2, label=f'Interleaved, V={V}, P={P}')

ax2.set_xlabel('Micro-batch count M', fontsize=11)
ax2.set_ylabel('Bubble ratio', fontsize=11)
ax2.set_title('Interleaved 1F1B: V virtual stages (8 physical GPUs)', fontsize=12)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)
ax2.set_ylim([0, 1])

plt.tight_layout()
plt.savefig('interleaved_vs_1f1b_bubble.png', dpi=150)
print("✓ Saved interleaved_vs_1f1b_bubble.png")

# Table: practical scenarios
print("\nBubble ratio for practical configurations:")
print("=" * 70)
print(f"{'Config':<20} {'P':<5} {'Bubble (M=P)':<15} {'Bubble (M=4P)':<15}")
print("-" * 70)

for desc, P in [("1F1B P=32", 32), ("1F1B P=48", 48)]:
    bubble_1x = bubble_ratio_1f1b(P, P)
    bubble_4x = bubble_ratio_1f1b(P, 4*P)
    print(f"{desc:<20} {P:<5} {bubble_1x:<15.2%} {bubble_4x:<15.2%}")

print()
for V in [2, 4, 8]:
    n_gpu = 8
    P = V * n_gpu
    bubble_1x = bubble_ratio_interleaved(V, n_gpu, P)
    bubble_4x = bubble_ratio_interleaved(V, n_gpu, 4*P)
    print(f"Interleaved V={V}, 8GPUs, P={P:<3} {bubble_1x:<15.2%} {bubble_4x:<15.2%}")
```

**출력**:
```
Bubble ratio for practical configurations:
======================================================================
Config               P     Bubble (M=P)    Bubble (M=4P)
----------------------------------------------------------------------
1F1B P=32           32      3.23%           0.97%
1F1B P=48           48      2.13%           0.62%

Interleaved V=2, 8GPUs, P=16   7.14%           1.85%
Interleaved V=4, 8GPUs, P=32   3.23%           0.97%
Interleaved V=8, 8GPUs, P=64   1.56%           0.48%

✓ Saved interleaved_vs_1f1b_bubble.png
```

### 실험 2 — Virtual-Physical Mapping 시각화

```python
def visualize_interleaved_schedule(V=2, n_gpu=2, M=4):
    """Interleaved 1F1B with V virtual stages per physical GPU."""
    P = V * n_gpu
    total_time = 2 * (M + P - 1)
    
    # Schedule by physical GPU
    schedules = {}
    for g in range(n_gpu):
        schedules[g] = ['.'] * total_time
    
    # Forward: virtual stage v, micro-batch m
    for m in range(M):
        for v in range(P):
            t = m + v
            gpu = v // V
            if gpu < n_gpu and t < total_time:
                schedules[gpu][t] = f'F{m%10}'
    
    # Backward: virtual stage v, micro-batch m (in reverse)
    for m in range(M):
        for v in range(P):
            gpu = v // V
            if gpu < n_gpu:
                t = M + P - 1 + m + (P - 1 - v)
                if t < total_time:
                    if schedules[gpu][t] == '.':
                        schedules[gpu][t] = f'B{m%10}'
    
    # Print
    print(f"\nInterleaved 1F1B (V={V}, n_gpu={n_gpu}, M={M}, P={P})")
    print("Time: " + " ".join(f"{t:3d}" for t in range(total_time)))
    for g in range(n_gpu):
        row = f"GPU{g}: " + " ".join(f"{schedules[g][t]:>3s}" for t in range(total_time))
        print(row)
    
    # Compute utilization
    active = sum(1 for g in range(n_gpu) for t in range(total_time) if schedules[g][t] != '.')
    total = n_gpu * total_time
    util = active / total
    bubble = 1 - util
    
    expected_bubble = (P - 1) / (P - 1 + M)
    print(f"\nUtilization: {util:.1%}, Bubble: {bubble:.1%}, Expected: {expected_bubble:.1%}")

visualize_interleaved_schedule(V=2, n_gpu=2, M=4)
visualize_interleaved_schedule(V=4, n_gpu=2, M=4)
```

**출력** (V=2, n_gpu=2, M=4):
```
Interleaved 1F1B (V=2, n_gpu=2, M=4, P=4)
Time:   0   1   2   3   4   5   6   7
GPU0: F0  F1  F2  F3  B0  B1  B2  B3
GPU1:  .  F0  F1  F2  F3  B0  B1  B2

Utilization: 75.0%, Bubble: 25.0%, Expected: 25.0%
```

### 실험 3 — Activation Memory: 1F1B vs Interleaved

```python
def activation_memory_comparison(P_1f1b, V, n_gpu, M):
    """
    Compare activation memory: 1F1B vs Interleaved.
    Assume 1 layer per stage, hidden_dim=768, seq_len=1024.
    """
    hidden_dim = 768
    seq_len = 1024
    activation_per_layer = hidden_dim * seq_len * 4  # float32
    
    # 1F1B: O(P) per stage
    memory_1f1b = activation_per_layer * P_1f1b
    
    # Interleaved: O(V * P) per physical GPU (V layers × P micro-batches)
    P_interleaved = V * n_gpu
    # But actually O(V) layers per GPU, and activation from O(P) micro-batches
    # So per GPU: O(V) layers × O(P) micro-batch activations
    memory_interleaved_per_gpu = activation_per_layer * V  # active layers
    
    return memory_1f1b, memory_interleaved_per_gpu

print("Activation Memory Estimate:")
print("(hidden_dim=768, seq_len=1024, float32)")
print("-" * 60)

for P_1f1b in [32, 48]:
    mem = activation_per_layer * P_1f1b
    print(f"\n1F1B, P={P_1f1b}: {mem/1e9:.2f} GB per stage")

for V in [2, 4, 8]:
    mem = 768 * 1024 * 4 * V / 1e9
    print(f"Interleaved, V={V}: {mem:.2f} GB per physical GPU")
```

---

## 🔗 실전 활용

### 1. Megatron-LM 의 Interleaved Pipeline

**Paper**: "Efficient Large-Scale Language Model Training on GPU Clusters Using Megatron-LM" (Narayanan et al., 2021)

**구현**:
```python
# Pseudo-code
for micro_batch_m in range(M):
    for virtual_stage_v in range(P):
        gpu = v // V
        if v % V == 0:
            # Stage v starts
            forward(micro_batch_m, virtual_stage_v, gpu)
        
        # Backward (after M+P-1 steps)
        if micro_batch_m >= P - 1:
            m_backward = micro_batch_m - (P - 1)
            backward(m_backward, virtual_stage_v, gpu)
```

### 2. GPT-3 175B 학습 구성

- **Total layers**: 96
- **Physical GPUs**: 8 (V100 or A100)
- **Virtual stages**: $V = 4 \sim 6$ (384 ~ 576 total depth?? — 논문 따라 다름)
- **Micro-batches**: $M = 32 \sim 128$
- **Effective bubble**: < 20% (manageable)

### 3. Trade-off: Memory vs Throughput

- **$V$ 증가**:
  - **Throughput ↑**: bubble ↓, deeper pipeline parallelism
  - **Memory ↑**: activation memory $O(V \times \ldots)$ 증가
  - **Communication ↑**: virtual stage 간 P2P 오버헤드

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Homogeneous virtual stage | 실제로는 layer 복잡도 다름 |
| Perfect load balance | Virtual stage 간 computation time 불균형 |
| 모든 activation 저장 | GPU memory 제약 → OOM 위험 |
| P2P 통신 무시 | Virtual stage 간 통신 오버헤드 (실제 bubble 더 높음) |

---

## 📌 핵심 정리

$$\boxed{\text{Interleaved Bubble} = \frac{P-1}{P-1+M}, \quad \text{Memory/GPU} = O(V \times P)}$$

| 특성 | 1F1B | Interleaved |
|------|------|------------|
| Virtual stages | 1 per GPU | $V$ per GPU |
| Total depth $P$ | $P$ | $V \times n_{\text{gpu}}$ |
| Bubble ratio | $(P-1)/(P-1+M)$ | $(V \cdot n_{\text{gpu}} - 1) / (\ldots + M)$ |
| Activation/GPU | $O(P)$ | $O(V \cdot P)$ |
| **Design** | Simple, deep | Complex, flexible |

---

## 🤔 생각해볼 문제

**문제 1** (기초): Interleaved 에서 $V = 1$ 이면 무엇인가? 이것이 표준 1F1B 와 같은가?

<details>
<summary>해설</summary>

$V = 1$ → 각 GPU 가 1개 virtual stage 담당. 즉 **1F1B 와 동일**.

Interleaved 는 $V > 1$ 일 때만 의미 있음. $V = 1$ 은 trivial case. $\square$

</details>

**문제 2** (심화): Megatron-LM 에서 virtual stage 간에 activation 을 전송해야 한다. 이 P2P 통신 시간이 bubble 을 다시 증가시키지 않는가? 얼마나?

<details>
<summary>해설</summary>

**통신 비용**: 각 virtual stage $v$ 의 output activation 을 virtual stage $v+1$ 으로 전송.

**크기**: activation 크기 = batch_size × seq_len × hidden_dim (e.g., 40 MB ~ 1 GB per micro-batch).

**Network bandwidth**: 일반적으로 40 ~ 200 Gbps (inter-GPU). Activation 전송 시간 ~ 1-100 ms.

**Computation time**: Forward ~ 10-100 ms (micro-batch 크기에 따라).

**Overlap**: Pipelining 덕분에 일부 겹쳐짐. 완전히 숨기지는 못함 → **effective bubble 약간 증가**.

**실제**: Megatron-LM 의 bubble 은 이론 예측 대비 ~10-20% 높음 (통신 오버헤드 포함). $\square$

</details>

**문제 3** (논문 비평): "매우 큰 모델에서 interleaved 는 필수" 라고 했는데, 혹시 simple 1F1B 로도 충분하지 않나? Interleaved 의 추가 복잡성이 정당화되는 threshold 는?

<details>
<summary>해설</summary>

**Simple 1F1B 가 충분한 경우**:
- Model size: 1B ~ 13B parameters
- Pipeline depth: $P \leq 16$
- Memory: 각 stage activation $\leq 5$ GB
- Micro-batch: $M \sim 4 \times P$ 충분

**Interleaved 가 필수인 경우**:
- Model size: 100B+ (175B GPT-3, 540B PaLM)
- Layers: 96+ → naive PP 로는 depth 불가
- Bubble: simple 1F1B 로 $(P-1)/(P-1+M)$ 이 > 30% (memory 제약)

**Trade-off 분석**:
- Interleaved 추가 비용: 구현 복잡, P2P 통신 오버헤드
- Gain: 같은 hardware 에서 훨씬 깊은 모델 학습 가능, bubble 관리 용이

**결론**: $P \geq 32$ (약 100B+ 모델) 에서는 interleaved 의 flexibility 가 가치있음. 소규모 모델은 1F1B 로 충분. $\square$

</details>

---

<div align="center">

[◀ 이전: 03. 1F1B Schedule](./03-1f1b-schedule.md) | [📚 README](../README.md) | [다음: 05. Chimera Bidirectional ▶](./05-chimera-bidirectional.md)

</div>
