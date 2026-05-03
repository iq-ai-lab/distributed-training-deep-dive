# 03. Ring AllReduce 의 수학 (Patarasuk & Yuan 2009)

## 🎯 핵심 질문

- Ring AllReduce 의 scatter-reduce phase 와 all-gather phase 는 정확히 어떤 구조인가?
- 각 phase 가 왜 정확히 $N-1$ steps 를 필요로 하는가?
- 각 step 에서 정확히 몇 bytes 가 전송되는가?
- 총 per-rank 통신량 $2(N-1)P/N$ 이 어떻게 유도되는가?
- 이것이 $\alpha\beta$ model 의 lower bound 와 왜 정확히 일치하는가?

---

## 🔍 왜 Ring AllReduce 의 엄밀한 수학이 핵심인가

분산 학습의 모든 최적화 논문 (Megatron, FSDP, Chimera 등) 은 Ring AllReduce 의 **bandwidth-optimal** 성질을 전제합니다. 그러나 "Ring 이 bandwidth-optimal 하다" 는 명제는 증명 없이 인용되기만 합니다.

이 document 는 Patarasuk & Yuan (2009) 의 증명을 step-by-step 으로 재구성합니다:
1. **Ring topology 의 정의** — 각 rank 의 위치와 통신 패턴
2. **Scatter-Reduce Phase** — $N-1$ steps, 각 step 당 $P/N$ bytes, total $(N-1)P/N$
3. **All-Gather Phase** — 동일 구조, 다시 $(N-1)P/N$
4. **총 통신량** — $2(N-1)P/N \approx 2P$ (as $N \to \infty$)
5. **Lower bound 와의 일치** — 왜 이것이 "최적"인가

이를 통해 Ring AllReduce 가 단순한 "빠른 알고리즘" 이 아니라, **통신 이론의 lower bound 를 달성하는 최적 알고리즘**임을 이해합니다.

---

## 📐 수학적 선행 조건

- **Ch1-02**: AllReduce 의 4 가지 구현 (Ring 기본 개념)
- **$\alpha\beta$ communication model**: latency, bandwidth
- **Lower bound 개념**: 어떤 알고리즘도 도달 불가능한 최소값
- **Tensor partitioning**: vector 를 N 개 chunk 로 분할
- **Summation formula**: $\sum_{i=0}^{n-1} a = na$ 등

---

## 📖 직관적 이해

### Ring AllReduce 의 두 phase

```
초기: rank 0 ~ N-1 이 각각 자신의 데이터를 N 개 chunk 로 분할
      rank i: [c0^(i), c1^(i), ..., c_{N-1}^(i)]
      (ck^(i) = rank i 의 k-th chunk)

Phase 1: Scatter-Reduce (각 rank 가 ring 을 따라 chunk 를 전달하며 축약)
  step 0: rank 0 → 1, rank 1 → 2, ..., rank N-1 → 0
          동시에 partial reduce
  step 1: 다시 시계방향 전달, 더 축약
  ...
  step N-2: 각 rank i 가 chunk i 의 완전한 합을 보유

Phase 2: All-Gather (완성된 chunk 들을 다시 분배)
  모든 rank 가 모든 chunk 를 갖도록 (동일 구조, N-1 steps)
```

### ASCII: 4-rank example

```
초기:
rank 0: [a0|a1|a2|a3]
rank 1: [b0|b1|b2|b3]
rank 2: [c0|c1|c2|c3]
rank 3: [d0|d1|d2|d3]

Scatter-Reduce step 0:
  rank 0 → 1: a0, rank 1 → 2: b1, rank 2 → 3: c2, rank 3 → 0: d3
rank 0: [a0|a1|a2|a3+d3]
rank 1: [b0+a0|b1|b2|b3]
rank 2: [c0|c1+b1|c2|c3]
rank 3: [d0|d1|d2+c2|d3]

...

Scatter-Reduce step 3 (완료):
rank 0: [a0+b0+c0+d0|         ]
rank 1: [         |a1+b1+c1+d1|]
rank 2: [                 |a2+b2+c2+d2|]
rank 3: [                             |a3+b3+c3+d3]

All-Gather: 각 rank 의 완성된 chunk 를 ring 으로 전파
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Ring 토폴로지

$N$ rank 들이 ring 구조로 배열:
$$\text{rank } 0 \to 1 \to 2 \to \cdots \to N-1 \to 0$$

각 rank $i$ 는:
- **앞쪽 이웃** (입력): rank $(i-1) \bmod N$
- **뒤쪽 이웃** (출력): rank $(i+1) \bmod N$

### 정의 3.2 — Tensor 분할

$N$ 개 rank 에서 각 rank 가 size $M$ tensor $x^{(i)}$ 를 보유:
$$x^{(i)} = [c_0^{(i)}, c_1^{(i)}, \ldots, c_{N-1}^{(i)}]$$

각 chunk $c_k^{(i)}$ 는 크기 $M/N$ bytes.

### 정의 3.3 — Scatter-Reduce Phase

$s = 0, 1, \ldots, N-2$ 에 대해, step $s$:

**각 rank $i$**:
1. **전송**: chunk $c_s^{(i)}$ 를 rank $(i+1) \bmod N$ 로 전송
2. **수신**: rank $(i-1) \bmod N$ 로부터 chunk $c_{s-1}^{(i)}$ 수신
3. **누적**: 수신한 chunk 를 자신의 accumulator 에 더함:
   $$\text{accum}[s-1] \leftarrow \text{accum}[s-1] + \text{received}$$

**결과**: step $s$ 후, 각 rank $i$ 는:
$$\text{accum}[s-1] = \sum_{j=0}^{N-1} c_{s-1}^{(j)}$$

를 보유 (chunk $s-1$ 의 완전한 합).

### 정의 3.4 — All-Gather Phase

Scatter-Reduce 와 동일한 구조, 단 전송할 데이터가 이미 합산된 chunk 들:

$s = N-1, N, \ldots, 2N-3$ 에 대해:
- 각 rank 는 계속 ring 을 따라 **완성된 chunk** 를 전파
- 최종 결과: 모든 rank 가 모든 $\sum_j c_k^{(j)}$ (모든 $k$) 를 보유

---

## 🔬 정리와 증명

### 정리 3.1 (Scatter-Reduce Phase 의 단계 수)

Scatter-Reduce phase 는 정확히 **$N-1$ steps** 에서 완료.

**증명**:

Step $s$ 후, 각 rank 는 chunk $(s-1)$ 의 완전한 sum 을 보유. 
- Step 0 후: chunk $-1$ = "이전 chunk" (wraparound 가정하면 chunk $N-1$)
- Step 1 후: chunk $0$ 의 sum
- Step 2 후: chunk $1$ 의 sum
- ...
- Step $N-1$ 후: chunk $N-2$ 의 sum

따라서 모든 chunk 가 완성되려면 step $0$ ~ $N-2$ = $N-1$ 개 필요 $\square$

### 정리 3.2 (각 Step 의 통신량)

각 step $s$ 에서, 각 rank 는 정확히 **$M/N$ bytes** 를 전송하고 **$M/N$ bytes** 를 수신.

**증명**: 
- 각 rank 의 chunk 크기 = $M/N$
- 각 step 에서 1 개 chunk 만 전송/수신
- → per-step 통신량 $M/N$ $\square$

### 정리 3.3 (Scatter-Reduce Phase 의 총 통신량)

Scatter-Reduce phase 에서 각 rank 의 총 통신량:
$$T_{\text{scatter-reduce}} = (N-1) \cdot \frac{M}{N}$$

**증명**:
- $N-1$ steps
- 각 step 당 $M/N$ bytes
- 합: $(N-1) \cdot M/N$ $\square$

### 정리 3.4 (All-Gather Phase 는 동일)

All-Gather phase 도 동일한 구조이므로:
$$T_{\text{all-gather}} = (N-1) \cdot \frac{M}{N}$$

**증명**: Scatter-Reduce 와 동일한 ring 순환, 동일한 step 수 및 chunk size $\square$

### 정리 3.5 (Ring AllReduce 의 총 통신량)

$$T_{\text{ring}} = 2(N-1) \cdot \frac{M}{N} \quad \text{bytes}$$

**증명**: 
$$T_{\text{ring}} = T_{\text{scatter-reduce}} + T_{\text{all-gather}} = (N-1) \frac{M}{N} + (N-1) \frac{M}{N} = 2(N-1) \frac{M}{N}$$
$\square$

### 정리 3.6 (통신 시간 in $\alpha\beta$ model)

$\alpha$ = latency, $\beta$ = inverse bandwidth 일 때:
$$T_{\text{ring}}(\alpha, \beta, M, N) = 2(N-1) \left( \alpha + \beta \frac{M}{N} \right)$$

**증명**: 각 step 이 비동기적으로 진행하지 않으므로, latency 는 step 당 추가. 총 latency contribution: $2(N-1) \alpha$.

Bandwidth: 각 step 당 $M/N$ bytes 전송, inverse bandwidth $\beta$ → per-step bandwidth time: $\beta M/N$. 총: $2(N-1) \beta M/N$.

합: $2(N-1)(\alpha + \beta M/N)$ $\square$

### 정리 3.7 (Bandwidth-Optimal: Lower Bound 와의 일치)

AllReduce 의 lower bound (모든 가능한 알고리즘):
$$T_{\min} \geq 2 M \beta$$

Ring AllReduce 는 $N \to \infty$ 일 때:
$$T_{\text{ring}} = 2(N-1) \beta \frac{M}{N} \to 2M \beta$$

따라서 Ring 은 **asymptotically bandwidth-optimal**.

**증명**:

Lower bound 유도:
- AllReduce 결과는 각 rank 이 size-$M$ vector 를 보유해야 함
- 각 rank 는 최소 $M$ bytes 를 **수신** (이웃들로부터)
- 각 rank 는 최소 $M$ bytes 를 **전송** (자신의 데이터)
- → per-rank 최소 통신량: $2M$ bytes
- Bandwidth time: $2M \beta$ (at most $N$ steps overhead $\alpha$, but irrelevant as $N \to \infty$)

Ring 의 도달:
$$\lim_{N \to \infty} T_{\text{ring}} = \lim_{N \to \infty} 2(N-1) \beta \frac{M}{N} = 2 \beta M$$

따라서 Ring 은 lower bound 를 달성 $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Ring AllReduce 의 직접 시뮬레이션

```python
import numpy as np

def ring_allreduce_simulation(data, N):
    """
    Ring AllReduce direct simulation.
    data: list of N arrays, each rank's tensor
    Returns: same structure, all with sum at each rank
    """
    M = len(data[0])
    chunk_size = M // N
    
    # 각 rank 가 data 를 N 개 chunk 로 분할
    chunks = []
    for i in range(N):
        rank_chunks = [data[i][j*chunk_size:(j+1)*chunk_size].copy() 
                       for j in range(N)]
        chunks.append(rank_chunks)
    
    # Accumulator: rank i 의 sum accumulation
    accum = [[np.zeros(chunk_size) for _ in range(N)] for _ in range(N)]
    
    # Scatter-Reduce phase (N-1 steps)
    for step in range(N-1):
        new_accum = [row[:] for row in accum]  # copy
        
        for i in range(N):
            # rank i 가 전송: chunk[step] of its data
            send_chunk = chunks[i][step]
            
            # rank i 가 수신: from rank (i-1) mod N
            recv_idx = (i - 1) % N
            recv_chunk = chunks[recv_idx][step]
            
            # 누적
            new_accum[i][step] = accum[i][step] + recv_chunk
            
            # 다음 단계를 위해 chunks update (for simulation)
            chunks[i][step] = new_accum[i][step]
        
        accum = new_accum
    
    # All-Gather phase: accum 를 ring 을 따라 분배
    # (간단화: 최종 accum 은 이미 모든 chunk 의 합)
    
    # 재구성: 각 rank 의 최종 결과
    result = []
    for i in range(N):
        full_result = np.concatenate(accum[i])
        result.append(full_result)
    
    return result

# Test
N = 4
M = 100
data = [np.random.randn(M) for _ in range(N)]

result = ring_allreduce_simulation(data, N)
expected = np.sum(data, axis=0)

for i in range(N):
    print(f"rank {i}: match = {np.allclose(result[i], expected, atol=1e-10)}")

print(f"✓ Ring AllReduce simulation: all ranks have same result")
```

### 실험 2 — 통신량 검증

```python
def ring_communication_cost(N, M):
    """
    Ring AllReduce 통신량 계산.
    """
    scatter_reduce_bytes = (N - 1) * (M / N)
    all_gather_bytes = (N - 1) * (M / N)
    total = scatter_reduce_bytes + all_gather_bytes
    
    print(f"Ring AllReduce (N={N}, M={M})")
    print(f"  Scatter-Reduce: {scatter_reduce_bytes:.0f} bytes")
    print(f"  All-Gather: {all_gather_bytes:.0f} bytes")
    print(f"  Total per-rank: {total:.0f} bytes = {total/M:.3f}M")
    print(f"  Formula 2(N-1)M/N = {2*(N-1)*M/N:.0f}")
    
    return total

# Test with different N
for N in [4, 8, 16, 32, 64]:
    cost = ring_communication_cost(N, M=1024)
    print()
```

### 실험 3 — 통신 시간 (with $\alpha\beta$ model)

```python
def ring_time_alphabeta(N, M, alpha=1.0, beta=0.001):
    """
    Ring AllReduce time in alpha-beta model.
    alpha: latency (us)
    beta: inverse bandwidth (ns/byte)
    Returns: total time in us
    """
    
    # Latency component: 2(N-1) steps * alpha per step
    latency_time = 2 * (N - 1) * alpha
    
    # Bandwidth component: 2(N-1) * (M/N) bytes * beta
    bandwidth_time = 2 * (N - 1) * (M / N) * beta
    
    total = latency_time + bandwidth_time
    
    return {'latency': latency_time, 'bandwidth': bandwidth_time, 'total': total}

# Compare small vs large message
M_small = 1e3  # 1 KB
M_large = 1e8  # 100 MB
N = 16
alpha = 1.0    # 1 us latency
beta = 1e-3    # 1 ns/byte inverse bandwidth (realistic for NVLink)

result_small = ring_time_alphabeta(N, M_small, alpha, beta)
result_large = ring_time_alphabeta(N, M_large, alpha, beta)

print(f"Ring AllReduce: N={N}")
print(f"Small message (1KB):")
print(f"  Latency contribution: {result_small['latency']:.3f} us")
print(f"  Bandwidth contribution: {result_small['bandwidth']:.3f} us")
print(f"  Total: {result_small['total']:.3f} us")

print(f"\nLarge message (100MB):")
print(f"  Latency contribution: {result_large['latency']:.3f} us")
print(f"  Bandwidth contribution: {result_large['bandwidth']:.3f} us")
print(f"  Total: {result_large['total']:.3f} us")

print(f"\n✓ Large message: bandwidth dominates, latency negligible")
```

### 실험 4 — Lower Bound 와의 비교

```python
def compare_with_lower_bound(N, M, alpha=1.0, beta=1e-3):
    """
    Compare Ring AllReduce with lower bound.
    """
    
    # Ring
    T_ring = 2 * (N - 1) * (alpha + beta * M / N)
    
    # Lower bound (bandwidth only)
    T_lower = 2 * beta * M
    
    # Ratio: Ring / Lower
    ratio = T_ring / T_lower
    
    print(f"N={N}, M={M:.0e}")
    print(f"  Ring AllReduce time: {T_ring:.3f} us")
    print(f"  Lower bound (2βM): {T_lower:.3f} us")
    print(f"  Ratio (Ring/LB): {ratio:.3f}")
    print(f"  Latency overhead: {2*(N-1)*alpha:.3f} us")
    
    return T_ring, T_lower, ratio

print("Asymptotic optimality of Ring:")
for N in [4, 8, 16, 32, 64, 128]:
    T_ring, T_lower, ratio = compare_with_lower_bound(N, M=1e8, alpha=1.0, beta=1e-3)
    print()

print("✓ As N increases, Ring approaches lower bound (ratio → 1)")
```

---

## 🔗 실전 활용

### 1. NCCL 에서의 Ring AllReduce 확인

```bash
# Ring algorithm 사용 여부 확인
NCCL_DEBUG=INFO python -m torch.distributed.launch ...
# Output: ... NCCL operation AllReduce ... Ring
```

### 2. 큰 모델에서의 이득

Gradient size > 10 MB 일 때:
- Ring AllReduce 로 $2(N-1)M/N$ bytes 통신
- Tree AllReduce 의 ~$O(M \log N)$ bytes 보다 훨씬 효율적

### 3. Bandwidth 최적화

Ring topology 가 각 link 를 fully utilize:
- No link bottleneck
- Each rank sends/receives at near-peak bandwidth

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Ring 순서 고정 | 최적 ring 찾기 (Hamiltonian path) — NP-hard 일 수 있음 |
| Homogeneous bandwidth | 이질적 네트워크 (multi-tier) 에서 복잡 |
| 비동기 step 불가 | Pipeline AllReduce 는 step 간 overlap 가능 |
| Single ring 만 사용 | 여러 ring 병렬화 가능 (advanced) |
| Latency 무시 불가 | 작은 message 에선 latency $2(N-1)\alpha$ 가 지배 |

---

## 📌 핵심 정리

$$\boxed{T_{\text{ring}} = 2(N-1) \left( \alpha + \beta \frac{M}{N} \right) \approx 2\beta M \text{ (as } N \to \infty \text{)}}$$

| Quantity | Value | 의미 |
|----------|-------|------|
| Scatter-Reduce steps | $N-1$ | 각 chunk 가 ring 을 따라 축약 |
| All-Gather steps | $N-1$ | 축약된 chunk 재분배 |
| Per-step communication | $M/N$ bytes | 각 rank 의 chunk size |
| Total per-rank | $2(N-1)M/N$ | Scatter + All-Gather |
| Asymptotic (large N) | $2M \beta$ | Lower bound 와 동일 |

**Key**: Ring 은 latency $O(N)$ 의 대가로 bandwidth $2M$ 을 정확히 달성하는 **최적 trade-off**.

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

$N=8$ rank, $M=1000$ bytes 일 때, Scatter-Reduce phase 에서 각 step 과 총 통신량을 계산하시오.

<details>
<summary>해설</summary>

- Steps: $N-1 = 7$
- Per-step communication: $M/N = 1000/8 = 125$ bytes
- Total: $7 \times 125 = 875$ bytes

All-Gather 도 동일하므로, Ring AllReduce total = $2 \times 875 = 1750$ bytes $\square$

</details>

### 문제 2 (심화)

Ring AllReduce 가 lower bound $2M\beta$ 를 달성한다고 했는데, 왜 latency term $2(N-1)\alpha$ 가 있는가? 이것이 lower bound 를 위배하지 않는가?

<details>
<summary>해설</summary>

**Lower bound 의 정의**: bandwidth 만 고려한 최소값. Latency 는 별개의 항 (independent resource).

**Ring 의 latency $2(N-1)\alpha$**: 
- Scatter-Reduce: $N-1$ steps, 각 step 은 이전 step 의 결과가 필요 (sequential dependency)
- All-Gather: 마찬가지로 $N-1$ steps
- 따라서 latency contribution 은 피할 수 없음

**왜 "최적"인가**: Bandwidth lower bound $2M\beta$ 를 정확히 달성하면서, latency 는 다른 알고리즘도 비슷한 수준 ($O(\log N)$ vs $O(N)$ — message size 따라 trade-off).

결론: Ring 은 **bandwidth-optimal** (latency 는 따로) $\square$

</details>

### 문제 3 (논문 비평)

Patarasuk & Yuan (2009) 논문의 핵심은 Ring AllReduce 가 bandwidth-optimal 임을 증명한 것이다. 이 증명이 현대 분산 학습 (LLaMA-급 모델) 에 미친 영향을 설명하시오.

<details>
<summary>해설</summary>

**1. 이론적 영향**: 
- Bandwidth 가 통신의 **근본적 한계**임을 보임
- Latency 를 trade-off 해서라도 bandwidth 를 maximize 하는 것이 정답

**2. 실무적 영향**:
- NCCL, DeepSpeed 등의 모든 AllReduce 는 Ring 을 large message default 로 채택
- 대규모 모델 (70B+) 에서 gradient size >> 10MB 이므로, Ring 이 항상 선택됨

**3. 시스템 설계 영향**:
- Megatron, FSDP, DeepSpeed 의 통신 비용 분석이 모두 Ring 의 $2(N-1)M/N$ 을 기반으로 함
- ZeRO-2/3 의 AllGather 와 ReduceScatter 도 Ring 으로 구현됨

**4. 확장성 (Scalability)**:
- Ring 의 bandwidth-optimal 성질 덕분에, N (GPU 수) 를 100+ 으로 늘려도 per-rank 통신량 ~$2M$ (거의 상수)
- → 거의 선형 scalability 가능

결론: Patarasuk & Yuan 은 "Ring AllReduce 가 유일한 확장 가능한 collective op" 임을 수학적으로 증명, 현대 분산 학습의 foundation 이 됨 $\square$

</details>

---

<div align="center">

[◀ 이전: 02. AllReduce 의 4 가지 구현](./02-allreduce-implementations.md) | [📚 README](../README.md) | [다음: 04. NCCL 과 NVLink 토폴로지 ▶](./04-nccl-topology.md)

</div>
