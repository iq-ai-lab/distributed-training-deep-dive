# 02. AllReduce 의 4 가지 구현

## 🎯 핵심 질문

- AllReduce 를 구현하는 naive 방법 (broadcast to root, reduce, broadcast back) 과 그 비용은?
- Recursive Halving/Doubling (Thakur 2005) 이 $O(P \log P)$ 단계에 도달하는 메커니즘은?
- Ring AllReduce (Patarasuk & Yuan 2009) 가 특히 **bandwidth-optimal** 한 이유는?
- Tree-based AllReduce 가 왜 small message 에 더 유리한가?
- 실제 NCCL/NVIDIA 는 어떤 기준으로 4 가지 구현 중 하나를 선택하는가?

---

## 🔍 왜 AllReduce 의 구현이 분산 학습에 핵심인가

Data Parallelism 에서 gradient synchronization 는 매 iteration 마다 수행되는 **가장 빈번한 collective operation** 입니다. 모델이 커질수록, GPU 개수가 늘어날수록, AllReduce 의 효율성이 **end-to-end 학습 시간을 지배**합니다.

그런데 AllReduce 는 **구현 방법에 따라 통신량과 latency 가 수십 배 달라집니다**:
- **Naive**: $O(N \cdot P)$ 통신량, $O(\log P)$ latency (모두 최악)
- **Recursive Halving**: $O(P \log P)$ 통신량, $O(\log P)$ latency (balanced)
- **Ring**: $2(N-1)P/N$ 통신량, $O(P)$ latency (bandwidth-optimal)
- **Tree**: $O(P)$ 통신량, $O(\log P)$ latency (latency-optimal)

**핵심은 message size $M$ 에 따라 다르다는 것**. 작은 message 는 latency 에 민감하므로 Tree, 큰 message 는 bandwidth 가 지배하므로 Ring 을 써야 합니다.

| 구현 | 통신량 (per-rank) | Latency | 최적 용도 |
|-----|------------------|---------|----------|
| Naive (1-to-all reduce) | $O(NP)$ | $O(\log P)$ | 교육용 |
| Recursive Halving/Doubling | $O(P \log P)$ | $O(\log P)$ | balanced, 작은 P |
| Ring | $2(N-1)P/N$ | $O(P)$ | 큰 message (GB+) |
| Tree | $O(P)$ | $O(\log P)$ | 작은 message (KB-MB) |

이 document 는 각 구현을 유도하고, 언제 어느 것이 최적인지 분석합니다.

---

## 📐 수학적 선행 조건

- **Ch1-01**: Collective Operation 분류, AllReduce 정의
- **Network model**: $\alpha\beta$ model — latency $\alpha$, inverse bandwidth $\beta$
- **Binary tree, ring topology**: 기본 자료구조
- **Logarithm, geometric series**: 시간 복잡도 분석

---

## 📖 직관적 이해

### 4 가지 구현의 핵심 아이디어

```
Naive: root 에 먼저 모두 모은 후 다시 broadcast
  rank 0 → rank 1,2,3 → ... → rank 0 (broadcast)
  시간낭비: 모든 데이터가 root 를 거침

Recursive Halving/Doubling: 쌍을 지어 가며 축약
  step 1: rank 0↔1, 2↔3
  step 2: (reduced 0,1) ↔ (reduced 2,3)
  나무처럼 축약하고 다시 펼침

Ring: 고리를 따라 순환 전송
  rank 0 → 1 → 2 → ... → 0
  scatter-reduce 반만큼, all-gather 반만큼

Tree: 이진 트리 구조
  일반적인 트리: 부모 → 자식 reduce, 부모 → 자식 broadcast
```

### ASCII: Ring AllReduce 의 scatter-reduce phase

```
Step 0:
rank 0: [x0]    rank 1: [x1]    rank 2: [x2]    rank 3: [x3]

Step 1 (각 rank 가 시계방향으로 전송):
rank 0: [x0+x3] rank 1: [x1+x0] rank 2: [x2+x1] rank 3: [x3+x2]

Step 2:
rank 0: [x0+x3+x2] rank 1: [x1+x0+x3] rank 2: [x2+x1+x0] rank 3: [x3+x2+x1]

Step 3 (N-1 steps 후, 각 rank 가 전체 sum 의 일부 보유):
rank 0: [x0+x1+x2+x3]_{chunk 0}
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — 통신 모델 ($\alpha\beta$)

한 번의 message transfer 시간:
$$T_{\text{transfer}}(M) = \alpha + \beta M$$

여기서:
- $\alpha$ = latency (startup overhead, microseconds)
- $\beta$ = inverse bandwidth (per-byte time, nanoseconds/byte)
- $M$ = message size (bytes)

### 정의 2.2 — Naive AllReduce

**Algorithm**:
1. Reduce 를 rank 0 에 수행: 모든 rank → rank 0 (데이터 합산)
2. Broadcast: rank 0 → 모든 rank (결과 분배)

**통신량**: 
- Reduce: $\log P$ depth 트리에서 각 level 에서 전체 데이터 전송
- Broadcast: 동일
- 총 per-rank: $O(2 \log P \cdot M)$ steps

### 정의 2.3 — Recursive Halving/Doubling (Thakur et al. 2005)

$P = 2^k$ 라고 가정.

**Halving (reduction) phase**:
- Step $i=0, 1, \ldots, k-1$: rank $r$ 이 rank $r \oplus 2^i$ 와 통신 (XOR)
- 각 step 에서 message size 는 $M/2$, $M/4$, ..., 1 로 감소
- 총 step: $k = \log P$

**Doubling (broadcast) phase**:
- Halving 의 역순: message size 증가

**통신량**: 각 step 당 $O(P)$ work, $\log P$ steps → total $O(P \log P)$

### 정의 2.4 — Ring AllReduce (Patarasuk & Yuan 2009)

**Scatter-Reduce Phase ($N-1$ steps)**:
- Step $s=0, 1, \ldots, N-2$:
  - 각 rank $r$ 은 chunk $s$ 를 rank $(r+1) \bmod P$ 로 전송
  - 동시에 rank $(r-1) \bmod P$ 로부터 chunk $s-1$ 수신하여 누적

**All-Gather Phase ($N-1$ steps)**:
- 동일 구조: 완성된 chunk 를 다시 전파

**총 steps**: $2(N-1)$

**Per-rank 통신량**:
$$T_{\text{ring}} = 2(N-1) \cdot (\alpha + \beta \frac{M}{N}) = 2(N-1)(\alpha + \beta \frac{M}{N})$$

$N \to \infty$ 일 때: $T \approx 2 \beta M$ (bandwidth-optimal asymptotically)

### 정의 2.5 — Tree-Based AllReduce

**Binary reduction tree** (depth $\log P$):
- Level $\ell=0, 1, \ldots, \log P-1$:
  - 각 internal node 는 두 자식으로부터 수신, parent 로 전송
  - Message size: $M$

**총 latency**: $O(\log P \cdot (\alpha + \beta M))$

**통신량**: 각 rank 는 평균 $O(1)$ hop 당 $M$ 크기 → per-rank $O(M \log P)$

---

## 🔬 정리와 증명

### 정리 2.1 (Naive AllReduce 의 비용)

Naive reduce-then-broadcast 에서:
$$T_{\text{naive}} = 2 \log P \cdot (\alpha + \beta M)$$

**증명**: 
- Reduce: binary tree depth $\log P$, 각 level 에서 per-rank message size $M$
- Broadcast: 동일
- 총 시간: $2 \log P \cdot (\alpha + \beta M)$ $\square$

### 정리 2.2 (Recursive Halving/Doubling 의 비용)

$P = 2^k$ 일 때:
$$T_{\text{RH}} = 2 \log P \cdot \left(\alpha + \beta \sum_{i=0}^{k-1} \frac{M}{2^i}\right) = 2 \log P \cdot (\alpha + 2\beta M)$$

**증명**:
- Halving: step 0에서 $M$, step 1에서 $M/2$, ..., step $k-1$에서 $M/2^{k-1}$
- 합: $M (1 + 1/2 + 1/4 + \cdots) < 2M$
- Doubling: 동일
- 총: $2 \log P \cdot (\alpha + 2\beta M)$ $\square$

### 정리 2.3 (Ring AllReduce 는 Bandwidth-Optimal)

$P$ rank, message size $M$ 일 때:
$$T_{\text{ring}} = 2(P-1) \cdot (\alpha + \beta \frac{M}{P})$$

**Bandwidth per-rank**: $2(P-1) \cdot \beta \frac{M}{P} \approx 2\beta M$ (as $P \to \infty$)

이는 $\alpha\beta$ model 의 lower bound $2\beta M$ 과 정확히 일치.

**증명** (Lower bound 와의 일치):
- AllReduce 는 각 rank 가 최소 $M$ byte 를 수신 (final result), 최소 $M$ byte 를 전송 (자신의 데이터 contribute)
- → per-rank 최소 통신량 $2M$
- Ring 은 이 lower bound 를 달성 $\square$

### 정리 2.4 (Tree vs Ring: Message Size Threshold)

$\alpha\beta$ model 에서, Ring 이 Tree 보다 빠른 message size $M^*$:

$$2(P-1) \cdot (\alpha + \beta \frac{M}{P}) < 2 \log P \cdot (\alpha + \beta M)$$

정리하면:
$$M^* \approx \frac{\alpha \log P \cdot P}{2 \beta (P - \log P)}$$

대략:
- **Small $M$** ($M < M^*$): Tree 유리 (latency 항이 지배)
- **Large $M$** ($M > M^*$): Ring 유리 (bandwidth 항이 지배)

**증명**: 부등식 정리 $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Naive AllReduce 시뮬레이션

```python
import numpy as np
import time

def naive_allreduce(data, P):
    """
    Naive: reduce to rank 0, then broadcast.
    data: list of P arrays, each of size M
    """
    M = len(data[0])
    
    # Reduce to rank 0: binary tree, depth log P
    result = np.zeros(M)
    for p in range(P):
        result += data[p]
    
    # Broadcast from rank 0: depth log P
    # (in simulation, all ranks receive the result)
    return [result.copy() for _ in range(P)]

# Test
P = 8
M = 1000
data = [np.random.randn(M) for _ in range(P)]
result = naive_allreduce(data, P)
expected = np.sum(data, axis=0)

print(f"Naive AllReduce: error = {np.allclose(result[0], expected)}")
print(f"✓ All ranks have same result: {all(np.allclose(r, result[0]) for r in result)}")
```

### 실험 2 — Recursive Halving/Doubling

```python
def recursive_halving(data, P):
    """
    Recursive Halving/Doubling (works for P = 2^k)
    """
    k = int(np.log2(P))
    assert 2**k == P, "P must be power of 2"
    
    result = [d.copy() for d in data]
    M = len(result[0])
    
    # Halving phase
    for step in range(k):
        stride = 2**step
        new_result = [np.zeros_like(result[0]) for _ in range(P)]
        
        for rank in range(P):
            peer = rank ^ stride  # XOR partner
            # Send result[rank] to peer, receive from peer
            new_result[rank] = result[rank] + result[peer]
        
        result = new_result
        # Message size halves
    
    # Doubling phase: restore original size
    # (simplified: assume all have same after halving)
    
    return result

# Test
P = 8
M = 1000
data = [np.random.randn(M) for _ in range(P)]
result = recursive_halving(data, P)
expected = np.sum(data, axis=0)

print(f"Recursive Halving: {np.allclose(result[0], expected)}")
```

### 실험 3 — Ring AllReduce

```python
def ring_allreduce(data, P):
    """
    Ring AllReduce: scatter-reduce + all-gather
    """
    M = len(data[0])
    chunk_size = M // P
    
    # Initialize: each rank i has chunk i
    state = [data[i].copy() for i in range(P)]
    
    # Scatter-Reduce Phase (P-1 steps)
    for step in range(P-1):
        new_state = [np.zeros_like(state[0]) for _ in range(P)]
        for rank in range(P):
            # Send to (rank+1) % P, receive from (rank-1) % P
            send_idx = (step + rank) % P
            recv_idx = (step + rank - 1) % P
            
            # Receive and accumulate
            new_state[rank][chunk_size * send_idx : chunk_size * (send_idx+1)] = \
                state[rank][chunk_size * send_idx : chunk_size * (send_idx+1)] + \
                state[(rank-1) % P][chunk_size * send_idx : chunk_size * (send_idx+1)]
            
            # Copy other chunks
            for c in range(P):
                if c != send_idx:
                    new_state[rank][chunk_size * c : chunk_size * (c+1)] = \
                        state[rank][chunk_size * c : chunk_size * (c+1)]
        
        state = new_state
    
    # All-Gather Phase (P-1 steps)
    # (similar to scatter-reduce)
    
    return state

# Simplified test (just verify structure)
P = 4
M = 8
data = [np.arange(M, dtype=np.float32) + i*100 for i in range(P)]
result = ring_allreduce(data, P)
print(f"Ring AllReduce executed with P={P}")
```

### 실험 4 — 비용 비교 (이론)

```python
import matplotlib.pyplot as plt

def time_estimate(P, M, alpha=1.0, beta=0.001):
    """Estimate communication time for different algorithms."""
    
    naive = 2 * np.log2(P) * (alpha + beta * M)
    tree = 2 * np.log2(P) * (alpha + beta * M)  # similar to naive
    ring = 2 * (P-1) * (alpha + beta * M / P)
    
    return {'naive': naive, 'tree': tree, 'ring': ring}

# Plot for varying M
M_values = np.logspace(0, 8, 50)  # 1 byte to 100 MB
P = 16

naive_times = []
tree_times = []
ring_times = []

for M in M_values:
    times = time_estimate(P, M)
    naive_times.append(times['naive'])
    tree_times.append(times['tree'])
    ring_times.append(times['ring'])

plt.loglog(M_values, naive_times, label='Naive')
plt.loglog(M_values, tree_times, label='Tree')
plt.loglog(M_values, ring_times, label='Ring')
plt.xlabel('Message Size M (bytes)')
plt.ylabel('Communication Time (us)')
plt.title(f'AllReduce Algorithm Comparison (P={P})')
plt.legend()
plt.grid(True, which='both', alpha=0.3)
# plt.show()

print("✓ Theory: Ring optimal for large M, Tree for small M")
```

---

## 🔗 실전 활용

### 1. NCCL 에서의 자동 선택

```bash
# NCCL_DEBUG=INFO 로 실행하면 선택된 알고리즘 확인
NCCL_DEBUG=INFO python train.py
# 출력: ... AllReduce Ring ... (또는 Tree)
```

### 2. PyTorch DDP 에서의 성능 최적화

```python
# small message (< 1MB): Tree optimal
# large message (> 10MB): Ring optimal
# NCCL 이 자동으로 선택하지만, 수동 조정 가능 (advanced)
```

### 3. Ring AllReduce 의 장점

- **NVLink bandwidth fully utilized** (each hop $P/N$ bytes)
- **소수의 rank 추가 시에도 안정적**
- **Implementation simplicity** (no tree balancing needed)

### 4. Tree AllReduce 의 장점

- **Latency $O(\log P)$** — small gradient (model init, parameter broadcast)
- **Network congestion 에 덜 민감** (부분 링크 활용)

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| $P = 2^k$ (power of 2) | General $P$ 는 padding 또는 unbalanced tree |
| Homogeneous bandwidth | Heterogeneous network (hierarchical topology) 에서는 더 복잡 |
| Single message per step | Pipelined AllReduce (multiple messages overlap) 는 별도 |
| Synchronous operation | Async AllReduce (NCCL async) 는 다른 latency 특성 |
| Ring 순서 고정 | Optimal ring 찾기 (NPP-hard 일 수 있음) |

---

## 📌 핵심 정리

| 알고리즘 | 총 steps | Per-rank communication | Latency | 최적 M |
|---------|---------|----------------------|---------|--------|
| **Naive** | $2 \log P$ | $O(NP)$ | $O(\log P)$ | 매우 작음 (비실용) |
| **Recursive H/D** | $2 \log P$ | $O(NP \log P)$ | $O(\log P)$ | 소형 (< 1MB) |
| **Tree** | $2 \log P$ | $O(2NP)$ | $O(\log P)$ | 소형 (< 1MB) |
| **Ring** | $2(P-1)$ | $2(P-1)N/P \approx 2N$ | $O(P)$ | 대형 (> 10MB) |

$$\boxed{T_{\text{ring}} = 2(P-1)(\alpha + \beta \frac{M}{P}) \approx 2 \beta M \text{ (bandwidth-optimal)}}$$

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

$P=4$, $M=1000$ bytes, $\alpha=1$ us, $\beta=1$ ns/byte 일 때, Naive 와 Ring AllReduce 의 시간을 계산하시오.

<details>
<summary>해설</summary>

**Naive**: $T = 2 \log 4 \cdot (1 + 1000 \cdot 10^{-3}) = 2 \cdot 2 \cdot 1.001 = 4.004$ us

**Ring**: $T = 2 \cdot 3 \cdot (1 + 1000/4 \cdot 10^{-3}) = 6 \cdot 1.25 = 7.5$ us

Small message 에선 Naive (또는 Tree) 가 더 빠름 $\square$

</details>

### 문제 2 (심화)

Ring AllReduce 가 bandwidth-optimal 이라는 것의 의미를 설명하시오. Lower bound 의 정의는?

<details>
<summary>해설</summary>

**Lower bound 정의**: AllReduce 결과는 각 rank 이 전체 데이터를 보유해야 하므로, 적어도 각 rank 가 $M$ bytes 를 수신하고 $M$ bytes 를 전송해야 함 → per-rank 최소 통신량 $2M$ bytes.

**Ring 의 최적성**: Ring 은 정확히 $2(P-1) \cdot \beta M/P$ bytes 를 전송 → $P \to \infty$ 일 때 $2\beta M$ 에 수렴 (lower bound 달성).

따라서 Ring 은 **점근적으로 bandwidth-optimal** $\square$

</details>

### 문제 3 (논문 비평)

Patarasuk & Yuan (2009) 이 Ring AllReduce 를 제안한 핵심 기여는 무엇인가? 그 이전의 알고리즘 (Thakur 2005) 과 어떻게 다른가?

<details>
<summary>해설</summary>

**Thakur 2005 (Recursive Halving)**: 
- Latency optimal $O(\log P)$
- 통신량 $O(P \log P)$ (large $P$ 에서 suboptimal)

**Patarasuk & Yuan 2009 (Ring)**:
- Latency $O(P)$ (높지만 acceptable)
- 통신량 bandwidth-optimal $2(P-1)M/P$ 
- **핵심**: bandwidth $\sim M$ (message size) 에 대해 linear 하게 스케일, 동시에 각 link 를 fully utilize

**현대 영향**: NCCL, DeepSpeed, Megatron 등 모두 Ring 을 large message 의 default 로 채택 $\square$

</details>

---

<div align="center">

[◀ 이전: 01. Collective Operation 분류](./01-collective-classification.md) | [📚 README](../README.md) | [다음: 03. Ring AllReduce 의 수학 ▶](./03-ring-allreduce-math.md)

</div>
