# 05. Bandwidth vs Latency Tradeoff

## 🎯 핵심 질문

- $\alpha\beta$ communication model 에서 한 message 의 전송 시간은 어떻게 구성되는가?
- 언제 latency 가 지배하고 (small message), 언제 bandwidth 가 지배하는가 (large message)?
- Threshold message size $M^*$ 는 어떻게 계산하는가?
- Tree AllReduce ($O(\log P)$ latency) vs Ring AllReduce ($O(P)$ latency) 를 선택하는 기준은?
- NCCL 이 자동으로 선택하는 message size 범위는?

---

## 🔍 왜 Bandwidth-Latency Tradeoff 가 분산 학습의 근본인가

AllReduce 알고리즘의 선택 (Tree vs Ring) 은 단순한 구현 차이가 아니라, **근본적인 통신 이론의 trade-off** 입니다:

- **Tree**: Latency 최적 $O(\log P)$, 하지만 각 rank 가 많은 데이터 전송 ($O(P)$ 통신량)
- **Ring**: Latency 높음 $O(P)$, 하지만 bandwidth 최적 (per-rank $2M$ bytes)

**Message size** 에 따라 어느 것이 더 빠른지 결정됩니다. 이를 정량화하는 것이 **$\alpha\beta$ model** 입니다.

모든 분산 학습의 성능 분석 (Megatron, FSDP, DeepSpeed) 은 이 모델을 기반으로 합니다. 따라서 이해하면, **왜 우리가 어떤 알고리즘을 쓰는지** 를 깊이 이해할 수 있습니다.

---

## 📐 수학적 선행 조건

- **Ch1-02, 03**: Tree 와 Ring AllReduce 의 통신량 및 steps
- **Network modeling**: Latency, bandwidth 의 정의
- **$\alpha\beta$ model**: 통신 성능의 standard model
- **Optimization**: threshold 찾기, derivative

---

## 📖 직관적 이해

### Latency vs Bandwidth 가 지배하는 영역

```
전송 시간 T = latency + bandwidth_time

Small message (1 KB):
  T ≈ latency (1 us) + bandwidth (1 ns × 1000 B = 1 us) ≈ 2 us
  → 절반이 latency (startup 에 낭비)

Large message (1 GB):
  T ≈ latency (1 us) + bandwidth (1 ns × 10^9 B = 1000 us) ≈ 1000 us
  → latency 무시할 수 있음 (bandwidth 지배)
```

### ASCII: Tree vs Ring 의 성능

```
메시지 크기 M 에 따른 AllReduce 시간:

Time ↑
  |
  |    Tree (O(log P) latency)
  |   /----------- 선형 증가
  |  /
  | /
  |/___________
  |          Ring (O(P) latency, 초기에 높음)
  |  \___
  |      \______ 가파른 상승 후 선형
  |          \
  |           \___________
  |________________________→ M (message size)
     M*

M < M*: Tree 유리 (latency 적음)
M > M*: Ring 유리 (bandwidth 최적)
```

### 구체적 예 (NVLink 환경, P=16 GPU)

```
Latency α = 1 us
Bandwidth β = 1 ns/byte (1 GB/s inverse)

Tree AllReduce:
  T_tree = log(16) × (1 + 1e-3 × M) ≈ 4(1 + M/1000) us
  M=1KB: 4 us
  M=1MB: 4000 us

Ring AllReduce:
  T_ring = 2×15 × (1 + 1e-3 × M/16) ≈ 30(1 + M/16000) us
  M=1KB: 32 us
  M=1MB: 2000 us → Ring 이 2배 빠름!

Threshold M*: 약 100 KB
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — $\alpha\beta$ Communication Model

한 message 의 전송 시간:
$$T(M) = \alpha + \beta M$$

여기서:
- $\alpha$ = startup latency (microseconds) — message 를 보내기 까지의 고정 지연
- $\beta$ = inverse bandwidth (nanoseconds per byte) — 각 byte 전송에 필요한 시간
- $M$ = message size (bytes)

**직관**: 첫 byte 는 느리게 (latency), 이후 bytes 는 bandwidth 에 따라 순차 전송.

### 정의 5.2 — Collective Operation 의 통신 비용

**AllReduce 의 총 시간** (synchronous, blocking):
$$T_{\text{AllReduce}}(\alpha, \beta, M, N, P) = \text{# of steps} \times \alpha + \text{total bytes per-rank} \times \beta$$

| Algorithm | Steps | Per-rank bytes | Total time |
|-----------|-------|---------------|-----------|
| **Tree** | $\log_2 P$ | $O(P \log P)$ | $\log P (\alpha + \beta M)$ |
| **Ring** | $2(P-1)$ | $2(P-1)M/P$ | $2(P-1)(\alpha + \beta M/P)$ |

### 정의 5.3 — Message Size Threshold

Tree 와 Ring 이 동일한 시간을 갖는 message size:
$$T_{\text{tree}}(M^*) = T_{\text{ring}}(M^*)$$

$$\log P (\alpha + \beta M^*) = 2(P-1)(\alpha + \beta M^*/P)$$

정리하면:
$$M^* = \frac{\alpha P [2(P-1) - \log P]}{2\beta[\log P - P(P-1)/P]}$$

**대략적 (large $P$)**:
$$M^* \approx \frac{\alpha P^2}{\beta}$$

### 정의 5.4 — Latency-Bounded vs Bandwidth-Bounded 영역

- **Latency-bounded** ($M \ll M^*$): 총 시간이 latency term 에 의해 지배 → Tree 유리
- **Bandwidth-bounded** ($M \gg M^*$): 총 시간이 bandwidth term 에 의해 지배 → Ring 유리

---

## 🔬 정리와 증명

### 정리 5.1 (Tree AllReduce 의 시간)

Tree-based AllReduce 의 총 시간:
$$T_{\text{tree}} = \log_2 P \times (\alpha + \beta M)$$

**증명**:
- **Latency**: binary tree 의 depth $\log P$, 각 level 에서 1 번 startup → $\log P \times \alpha$
- **Bandwidth**: 각 level 에서 message size $M$ 을 전송 → $\log P \times \beta M$
- 합: $\log P (\alpha + \beta M)$ $\square$

### 정리 5.2 (Ring AllReduce 의 시간)

Ring AllReduce 의 총 시간:
$$T_{\text{ring}} = 2(P-1) \left( \alpha + \beta \frac{M}{P} \right)$$

**증명**:
- **Latency**: $2(P-1)$ steps (scatter-reduce + all-gather), 각 step 에서 startup → $2(P-1) \times \alpha$
- **Bandwidth**: 각 step 에서 $M/P$ bytes 전송, $2(P-1)$ steps → $2(P-1) \times \beta M/P$
- 합: $2(P-1)(\alpha + \beta M/P)$ $\square$

### 정리 5.3 (Threshold Message Size)

Tree vs Ring 의 교차점 (crossover point):
$$M^* = \frac{\alpha P [2(P-1) - \log P]}{\beta [\log P - 2(P-1)/P]}$$

**증명**: $T_{\text{tree}}(M^*) = T_{\text{ring}}(M^*)$ 에서 $M^*$ 을 푼다:

$$\log P (\alpha + \beta M^*) = 2(P-1)(\alpha + \beta M^*/P)$$

$$\alpha \log P + \beta M^* \log P = 2\alpha(P-1) + 2\beta M^*(P-1)/P$$

$$\beta M^* [\log P - 2(P-1)/P] = \alpha [2(P-1) - \log P]$$

$$M^* = \frac{\alpha [2(P-1) - \log P]}{\beta [\log P - 2(P-1)/P]}$$

Simplify (큰 $P$ 에서): $M^* \approx \frac{\alpha P}{\beta}$ $\square$

### 정리 5.4 (어느 알고리즘이 더 빠른가)

$$T_{\text{tree}} < T_{\text{ring}} \iff M < M^*$$

**증명**: 
- $M$ 이 작을 때: $\alpha$ term 이 지배, $\log P < 2(P-1)$ 이므로 Tree 의 startup 이 적음
- $M$ 이 클 때: $\beta M$ term 이 지배, Ring 의 per-rank bandwidth $(2M/P)$ 가 Tree 의 $(M \log P)$ 보다 효율적
- Threshold 에서 equal $\square$

### 정리 5.5 (최적 알고리즘 선택)

NCCL 의 휴리스틱:
$$\text{Algorithm}^* = \begin{cases} \text{Tree} & M \leq M^* \\ \text{Ring} & M > M^* \end{cases}$$

**증명**: Dynamic programming 또는 greedy — 각 message size 에서 더 빠른 것을 선택 $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Tree vs Ring 시간 비교

```python
import numpy as np
import matplotlib.pyplot as plt

def allreduce_time_tree(P, M, alpha=1.0, beta=1e-3):
    """Tree AllReduce time (us)."""
    steps = np.log2(P)
    return steps * (alpha + beta * M)

def allreduce_time_ring(P, M, alpha=1.0, beta=1e-3):
    """Ring AllReduce time (us)."""
    steps = 2 * (P - 1)
    return steps * (alpha + beta * M / P)

def find_threshold(P, alpha=1.0, beta=1e-3):
    """Find crossover message size M*."""
    # Tree = Ring
    # log_2(P) * (alpha + beta*M) = 2(P-1) * (alpha + beta*M/P)
    # Solve for M
    
    log_p = np.log2(P)
    num = alpha * (2 * (P - 1) - log_p)
    denom = beta * (log_p - 2 * (P - 1) / P)
    
    if denom <= 0:
        return np.inf  # Ring always worse
    
    return num / denom

# Parameters
P = 16
alpha = 1.0  # 1 us latency
beta = 1e-3  # 1 ns/byte (inverse bandwidth)

# Message sizes
message_sizes = np.logspace(0, 8, 100)  # 1 byte to 100 MB

# Times
tree_times = [allreduce_time_tree(P, M, alpha, beta) for M in message_sizes]
ring_times = [allreduce_time_ring(P, M, alpha, beta) for M in message_sizes]

# Threshold
M_star = find_threshold(P, alpha, beta)

# Plot
plt.figure(figsize=(12, 7))
plt.loglog(message_sizes, tree_times, 'b-', label=f'Tree (depth {np.log2(P):.0f})', linewidth=2)
plt.loglog(message_sizes, ring_times, 'r-', label=f'Ring ({2*(P-1)} steps)', linewidth=2)
plt.axvline(M_star, color='green', linestyle='--', linewidth=2, label=f'Threshold M* = {M_star:.0e} B')
plt.fill_between(message_sizes, tree_times, ring_times, where=np.array(tree_times)<=np.array(ring_times), 
                 alpha=0.3, color='blue', label='Tree optimal')
plt.fill_between(message_sizes, tree_times, ring_times, where=np.array(tree_times)>np.array(ring_times), 
                 alpha=0.3, color='red', label='Ring optimal')
plt.xlabel('Message Size (bytes)', fontsize=12)
plt.ylabel('AllReduce Time (us)', fontsize=12)
plt.title(f'AllReduce Algorithm Selection (P={P}, α={alpha}us, β={beta}ns/B)', fontsize=13)
plt.legend(fontsize=11)
plt.grid(True, which='both', alpha=0.3)
plt.tight_layout()
# plt.show()

print(f"P={P} GPUs")
print(f"Threshold M*: {M_star:.2e} bytes = {M_star/1e6:.2f} MB")
print(f"At M=1 MB: Tree={allreduce_time_tree(P, 1e6):.1f}us, Ring={allreduce_time_ring(P, 1e6):.1f}us")
print(f"At M=100 MB: Tree={allreduce_time_tree(P, 100e6):.1f}us, Ring={allreduce_time_ring(P, 100e6):.1f}us")
```

### 실험 2 — 다양한 P 에서의 Threshold

```python
def threshold_vs_P(alpha=1.0, beta=1e-3):
    """Show how threshold changes with P."""
    
    P_values = [2, 4, 8, 16, 32, 64, 128, 256]
    thresholds = []
    
    for P in P_values:
        M_star = find_threshold(P, alpha, beta)
        thresholds.append(M_star)
        print(f"P={P:3d}: M* = {M_star:.2e} bytes ({M_star/1e6:.2f} MB)")
    
    # Plot
    plt.figure(figsize=(10, 6))
    plt.loglog(P_values, thresholds, 'o-', linewidth=2, markersize=8)
    plt.xlabel('Number of GPUs (P)', fontsize=12)
    plt.ylabel('Threshold Message Size M* (bytes)', fontsize=12)
    plt.title(f'Bandwidth-Latency Threshold vs P (α={alpha}us, β={beta}ns/B)', fontsize=13)
    plt.grid(True, which='both', alpha=0.3)
    # plt.show()

threshold_vs_P()
```

### 실험 3 — 실제 DDP 에서의 측정

```python
import torch
import torch.distributed as dist
import time

def benchmark_allreduce_by_size():
    """Measure actual AllReduce times."""
    
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device('cuda', rank)
    
    results = {}
    
    for size_mb in [0.1, 1, 10, 100]:
        size_bytes = int(size_mb * 1e6)
        tensor = torch.randn(size_bytes // 4, device=device, dtype=torch.float32)
        
        # Warmup
        for _ in range(3):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        
        # Benchmark
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(10):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        
        avg_time_us = (elapsed / 10) * 1e6
        results[size_mb] = avg_time_us
        
        if rank == 0:
            print(f"{size_mb:5.1f} MB: {avg_time_us:.1f} us")
    
    dist.destroy_process_group()
    return results

# Run with: torchrun --nproc_per_node=8 script.py
# results = benchmark_allreduce_by_size()
```

### 실험 4 — Latency vs Bandwidth Contribution 분해

```python
def decompose_time(P, M, alpha=1.0, beta=1e-3):
    """Decompose AllReduce time into latency and bandwidth components."""
    
    # Tree
    tree_latency = np.log2(P) * alpha
    tree_bandwidth = np.log2(P) * beta * M
    tree_total = tree_latency + tree_bandwidth
    
    # Ring
    ring_latency = 2 * (P - 1) * alpha
    ring_bandwidth = 2 * (P - 1) * beta * M / P
    ring_total = ring_latency + ring_bandwidth
    
    return {
        'tree': {'latency': tree_latency, 'bandwidth': tree_bandwidth, 'total': tree_total},
        'ring': {'latency': ring_latency, 'bandwidth': ring_bandwidth, 'total': ring_total}
    }

# Test
P = 16
for M_mb in [0.1, 1, 10, 100]:
    M = M_mb * 1e6
    decomp = decompose_time(P, M)
    
    print(f"\n--- {M_mb} MB ---")
    print(f"Tree: {decomp['tree']['latency']:.1f} (lat) + {decomp['tree']['bandwidth']:.1f} (bw) = {decomp['tree']['total']:.1f} us")
    print(f"Ring: {decomp['ring']['latency']:.1f} (lat) + {decomp['ring']['bandwidth']:.1f} (bw) = {decomp['ring']['total']:.1f} us")
    
    if decomp['tree']['total'] < decomp['ring']['total']:
        print(f"→ Tree 유리 (latency 지배)")
    else:
        print(f"→ Ring 유리 (bandwidth 지배)")
```

---

## 🔗 실전 활용

### 1. NCCL 에서 message size threshold 찾기

```bash
# 실제 DDP 로 벤치마크
python benchmark_allreduce.py

# 작은 message (< 1MB): Tree 선택됨
# 큰 message (> 10MB): Ring 선택됨
```

### 2. 경사 크기별 AllReduce 전략

```python
# Transformer model
# - Early layers: gradient 작음 (< 1MB) → Tree 유리
# - Middle layers: gradient 중간 (1-10 MB) → Tree/Ring 경계
# - Late layers: gradient 큼 (> 10 MB) → Ring 유리

# NCCL 이 자동으로 최적화하므로, 수동 개입 불필요
# 하지만 이해하면 bottleneck 분석에 도움
```

### 3. Custom AllReduce 구현 선택

```python
# 작은 모델: Tree AllReduce 강제
import os
os.environ['NCCL_ALGO'] = 'Tree'

# 큰 모델: Ring AllReduce 강제
os.environ['NCCL_ALGO'] = 'Ring'
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Linear $\alpha\beta$ model | 실제는 비선형 (버스트, congestion 등) |
| Synchronous blocking | Async AllReduce 는 overlap 가능 |
| Single message size | Multi-level (all-reduce + broadcast) 는 복합 |
| Ideal network | 실제 네트워크는 contention, jitter |
| Full bandwidth | PCIe/InfiniBand 는 여러 GPU 공유 |

---

## 📌 핵심 정리

$$\boxed{T(M) = \#\text{steps} \times \alpha + \text{(per-rank bytes)} \times \beta}$$

| 알고리즘 | Steps | Per-rank bytes | 최적 M | 최적 P range |
|---------|-------|---------------|--------|-------------|
| **Tree** | $\log P$ | $M \log P$ | $< M^*$ | 작은 P (< 32) |
| **Ring** | $2(P-1)$ | $2M(P-1)/P \approx 2M$ | $> M^*$ | 큰 P (> 8) |

$$\boxed{M^* \approx \frac{\alpha P}{\beta} \quad \text{(threshold)}}$$

**Key insight**: AllReduce 알고리즘 선택은 **message size 의 함수**. NCCL 이 자동으로 하지만, 이해하면:
- Gradient size 분석 → expected bottleneck 예측
- 통신 최적화 → latency vs bandwidth trade-off 조정 가능

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

$P=8$, $\alpha=1$ us, $\beta=1$ ns/byte 일 때, Tree vs Ring 의 교차점 $M^*$ 을 계산하시오.

<details>
<summary>해설</summary>

$$M^* = \frac{\alpha [2(P-1) - \log P]}{\beta [\log P - 2(P-1)/P]}$$

$$= \frac{1 \times [2 \times 7 - 3]}{10^{-3} [3 - 14/8]} = \frac{11}{10^{-3} \times 1.25} = \frac{11}{1.25} \times 10^3 = 8800 \text{ bytes} \approx 8.8 \text{ KB}$$

따라서 8.8 KB 에서 교차 — 작은 threshold 이므로, 대부분의 DLP gradient 는 Ring 사용 $\square$

</details>

### 문제 2 (심화)

Batch size 를 16 에서 64 로 늘렸을 때, gradient 크기가 4배 증가한다. AllReduce 시간도 4배 증가하는가? 왜?

<details>
<summary>해설</summary>

**Ring AllReduce 에서**:
- 시간: $T = 2(P-1) \left( \alpha + \beta \frac{4M}{P} \right) = 2(P-1)(\alpha + 4\beta M/P)$
- 원래: $T_0 = 2(P-1)(\alpha + \beta M/P)$
- 비율: $(T / T_0) = \frac{\alpha + 4\beta M/P}{\alpha + \beta M/P}$

**분석**:
- Large message 일 때 (bandwidth-dominated): $T / T_0 \approx 4$ (정확히 4배)
- Small message 일 때 (latency-dominated): $T / T_0 < 4$ (latency 는 scale 안 함)

**결론**: Large batch (대부분의 distributed training 에서) 는 거의 4배. 하지만 batch 가 작으면 latency overhead 로 인해 덜 scale $\square$

</details>

### 문제 3 (논문 비평)

$\alpha\beta$ 모델이 현대 GPU (NVLink 600 GB/s, 매우 낮은 latency) 에서 얼마나 정확한가? 가정이 깨지는 경우는?

<details>
<summary>해설</summary>

**정확성**:
- **Intra-node (NVLink)**: 매우 정확. Latency $\sim$ 100 ns, bandwidth $\sim$ 1 ns/byte (inverse), linear model 잘 맞음.
- **Inter-node (InfiniBand)**: 상대적으로 정확. 하지만 congestion, queuing effects 로 인해 큰 메시지는 deviation 있음.

**가정 깨지는 경우**:
1. **Pipelining**: message 가 여러 chunk 로 나뉘어 전송되면, step 수 < $O(P)$ 가능
2. **Congestion**: 여러 GPU 가 같은 링크 사용 → bandwidth 공유, $\beta$ 증가
3. **Bursty traffic**: network utilization 에 따라 actual bandwidth 변함
4. **Async/Overlap**: computation 과 communication 을 overlap 하면 기본 가정 (sequential steps) 위배

**대응**:
- $\alpha\beta$ 는 "baseline 모델" — actual performance 는 이보다 나을 수 있음 (overlap)
- Empirical 측정이 가장 정확

결론: $\alpha\beta$ model 은 **order-of-magnitude 추정용으로 충분**, detailed optimization 은 실제 benchmark 필요 $\square$

</details>

---

<div align="center">

[◀ 이전: 04. NCCL 과 NVLink 토폴로지](./04-nccl-topology.md) | [📚 README](../README.md) | [다음: Ch2-01. Data Parallelism 의 기본 ▶](../ch2-data-parallel/01-data-parallelism-basics.md)

</div>
