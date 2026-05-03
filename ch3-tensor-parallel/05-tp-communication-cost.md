# 05. TP 통신 비용 분석: AllReduce 의 실제 시간과 scaling

## 🎯 핵심 질문

- **Layer 당 4 AllReduce** (attention 2 + MLP 2) 의 실제 시간 비용은 얼마인가?
- NVLink (600GB/s) vs InfiniBand (25GB/s) 에서 TP 의 효율성이 어떻게 달라지는가?
- TP degree 증가에 따라 통신 비용이 어떻게 scaling 하는가? (P=2 vs 4 vs 8)
- **Intra-node TP vs inter-node TP**: 언제 TP를 선택하고, 언제 PP (pipeline parallelism) 를 우선하는가?
- Communication-compute overlap 으로 실제 통신 시간을 숨길 수 있는가?

---

## 🔍 왜 TP 통신 비용 분석이 핵심인가

TP 는 activation memory 를 1/P 로 줄이지만, **AllReduce 오버헤드** 를 가져옵니다:

$$\text{Effective throughput} = \frac{1}{1 + \frac{T_{\text{comm}}}{T_{\text{compute}}}}$$

**예시** (LLaMA 70B, TP=2):
- Compute time: ~100ms (forward+backward)
- AllReduce time (NVLink): ~50ms
- **Effective**: 100 / (100+50) = 66% efficiency
- **But inter-node** (IB): 2000ms → **2% efficiency** ✗

→ **TP 는 intra-node 에만 적합, inter-node 는 PP 우선**

| 네트워크 | 대역폭 | Latency | TP 적합 | 이유 |
|---------|-------|---------|--------|------|
| **NVLink** | **600 GB/s** | **100ns** | ✓ **최적** | 고속, 저지연 |
| PCIe Gen4 | 32 GB/s | ~1μs | △ 한계 | 충분하지만 느림 |
| **InfiniBand** | **25 GB/s** | **1-10μs** | ✗ **비추천** | 너무 느림 (TP → PP 우선) |
| Ethernet | 10 GB/s | ~10μs | ✗ **불가** | 완전 비추천 |

---

## 📐 수학적 선행 조건

- **Ch1-03**: Ring AllReduce bandwidth model
- **Communication cost model**: $T = \alpha (P-1) + \beta M$ (latency + bandwidth)
- **Forward-backward timing**: forward $T_f$, backward $T_b$
- **Compute vs communication overlap**: async 메커니즘

---

## 📖 직관적 이해

### AllReduce 통신 비용

Ring AllReduce (Ch1-03 재정리):
- **Scatter-reduce phase**: $(P-1)$ steps, 각 step 마다 $M/P$ bytes 송수신
- **All-gather phase**: $(P-1)$ steps, 동일

**총 시간**:
$$T_{\text{AR}} = 2(P-1) \frac{\beta M}{NB}$$

where:
- $M$ = message size (AllReduce input)
- $P$ = number of GPUs
- $B$ = link bandwidth
- $\beta$ = latency per hop
- $N$ = network hops (usually 2 for ring)

### TP Layer 의 통신 패턴

Transformer layer (attention + MLP):
- Forward: **attention output AllReduce (1회)** + **MLP output AllReduce (1회)**
- Backward: **QKV gradient AllReduce (1회)** + **MLP input gradient AllReduce (1회)**

타이밍:
```
Forward compute:    [Attn][MLP]
                      |     |
AllReduce:         AR(attn) AR(MLP)  (시간 낭비 가능, 하지만 sequential)
                      |     |
Backward compute:   [MLP][Attn]
                      |     |
AllReduce:         AR(MLP) AR(attn)  (역순)
```

**최적**: Backward MLP AllReduce 와 forward next layer compute 를 overlap

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Layer 당 AllReduce 비용

Transformer layer $l$ 의 forward pass:
$$T_{\text{forward}, l} = T_{\text{compute, attn}} + T_{\text{AR, attn-out}} + T_{\text{compute, mlp}} + T_{\text{AR, mlp-out}}$$

일반적 (no overlap):
$$T_{\text{forward}, l} = 2 T_{\text{compute}} + 2 T_{\text{AR}}$$

**AllReduce 비용**:
$$T_{\text{AR}}(M, P, B) = 2(P-1) \frac{M}{B} + \alpha (P-1)$$

where $\alpha$ = per-hop latency (~100ns NVLink, ~1μs InfiniBand).

### 정의 5.2 — Message size 계산

Attention AllReduce (QKV projection 출력):
- Hidden size: $d$, batch: $b$, sequence: $s$
- Per-GPU hidden after TP: $d/P$
- AllReduce message: $(b, s, d/P)$ = $bsd/P$ floats
- **Size $M_{\text{attn}} = 4 bsd / P$ bytes** (FP32)

MLP AllReduce (output projection):
- 동일: $M_{\text{mlp}} = 4bsd/P$

Per-layer total:
$$M_{\text{total}} = 2 \times \frac{4bsd}{P} = \frac{8bsd}{P}$$

### 정의 5.3 — Compute time (가정)

Forward pass:
- Attention: QKV proj + softmax attention + output proj = $\approx 2 (bsnd \log d)$ ops
- MLP: $\approx 8bsd$ ops (layer내 FFN)
- Total: $\approx 10 bsd$ ops per layer

Backward: 거의 동일 (gradient computation)

Per-layer compute time:
$$T_{\text{compute}} = \frac{10 bsd}{F}$$

where $F$ = GPU peak FLOPs (e.g., 312 TFLOPS for A100 FP32).

---

## 🔬 정리와 증명

### 정리 5.1 (TP 의 효율성 bound)

TP degree $P$ 에서 layer 당 compute time $T_c$ 와 communication time $T_{AR}$ 의 비율:

$$\rho = \frac{T_{AR}}{T_c} = \frac{2(P-1) M / (PB)}{T_c}$$

Efficiency:
$$\eta = \frac{1}{1 + \rho}$$

**증명**:

AllReduce cost (Shoeybi 2019, ring topology):
$$T_{AR} = 2(P-1) \frac{M}{B}$$

Per-layer message: $M = 8bsd/P$ (정의 5.2)

따라서:
$$T_{AR} = 2(P-1) \frac{8bsd}{PB} = \frac{16(P-1)bsd}{PB}$$

Compute (가정, FLOPs):
$$T_c = \frac{10bsd}{F}$$

Ratio:
$$\rho = \frac{T_{AR}}{T_c} = \frac{16(P-1)bsd}{PB} \cdot \frac{F}{10bsd} = \frac{1.6F(P-1)}{PB}$$

Efficiency:
$$\eta = \frac{1}{1 + 1.6F(P-1)/(PB)} = \frac{PB}{PB + 1.6F(P-1)} \approx \frac{PB}{1.6F(P-1)}$$

**For large P**: $\eta \approx \frac{B}{1.6F/P} = O(B/F) \times P$ (improving with P, but bounded by B/F) $\square$

### 정리 5.2 (NVLink vs InfiniBand 의 efficiency 차이)

A100 (F = 312 TFLOPS), batch=256, seq=2048, hidden=4096, layer=1:

$$T_c = \frac{10 \times 256 \times 2048 \times 4096}{312 \times 10^{12}} \approx 68 \text{ ms}$$

AllReduce message: $M = 8 \times 256 \times 2048 \times 4096 / P$

**For P=2** (intra-node, single NVLink):
$$T_{AR} = 2 \times 1 \times \frac{8 \times 256 \times 2048 \times 4096 / 2}{600 \times 10^9} \approx 22 \text{ ms}$$
$$\rho = 22/68 \approx 0.32$$
$$\eta \approx 0.75 \text{ (75% efficiency)} \quad \checkmark$$

**For P=4** (dual NVLink, 더 많은 bandwidth available):
$$T_{AR} = 2 \times 3 \times \frac{8 \times 256 \times 2048 \times 4096 / 4}{300 \times 10^9 \times 2} \approx 18 \text{ ms}$$
$$\eta \approx 0.79 \quad \checkmark$$

**For inter-node InfiniBand** (25 GB/s):
$$T_{AR} = 2 \times 1 \times \frac{M}{25 \times 10^9} \approx 527 \text{ ms}$$
$$\rho = 527/68 \approx 7.75$$
$$\eta \approx 0.11 \text{ (11% efficiency)} \quad \times \text{ UNACCEPTABLE}$$

**결론**: NVLink intra-node 에서 75%+ efficiency, inter-node InfiniBand 에서 <15% efficiency $\square$

### 정리 5.3 (TP + PP trade-off)

N GPU 를 TP degree $P_t$ 와 pipeline degree $P_p$ 로 분할 (총 DP = N / (P_t P_p)):

**TP 의 communication 비용**:
$$T_{\text{TP}} \propto P_t \text{ (AllReduce 횟수는 layer 당 4회, 하지만 더 느린 inter-GPU network))}$$

**PP 의 bubble 비용**:
$$T_{\text{PP}} \propto \frac{P_p - 1}{P_p + M - 1} \quad \text{(GPipe, M microbatch)}$$

**Optimization**:
- **NVLink**: TP 우선 ($P_t = 4, 8$ 가능), PP 보조 ($P_p = 2$)
- **InfiniBand**: PP 우선 ($P_p = 4, 8$), TP 제한 ($P_t = 1, 2$)
- **Mixed**: TP intra-node (NVLink), PP inter-node (IB)

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — AllReduce 시간 측정 (NVLink vs InfiniBand)

```python
import torch
import torch.distributed as dist
import time

def measure_allreduce_time(tensor_size_mb, rank, world_size, backend='nccl'):
    """
    AllReduce 실제 시간 측정
    """
    device = torch.device(f'cuda:{rank}')
    
    # Create tensor
    num_elements = (tensor_size_mb * 1024 * 1024) // 4  # FP32
    tensor = torch.randn(num_elements, device=device)
    
    # Warm up
    for _ in range(5):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        torch.cuda.synchronize()
    
    # Measure
    torch.cuda.synchronize()
    start = time.time()
    
    num_iterations = 100
    for _ in range(num_iterations):
        dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    per_iter = elapsed / num_iterations * 1000  # ms
    
    if rank == 0:
        bw_achieved = (tensor_size_mb * world_size) / per_iter  # MB/s
        print(f"AllReduce ({tensor_size_mb} MB, {world_size} GPUs, {backend}):")
        print(f"  Per-iteration time: {per_iter:.2f} ms")
        print(f"  Achieved bandwidth: {bw_achieved:.0f} MB/s")
    
    return per_iter

# Run (simulated for single GPU, actual distributed would use NCCL)
# measure_allreduce_time(tensor_size_mb=100, rank=0, world_size=4, backend='nccl')
```

### 실험 2 — Layer 당 AllReduce 횟수와 message size 계산

```python
def estimate_tp_communication_cost(num_layers=24, hidden_size=4096, ffn_size=16384,
                                   batch_size=256, seq_len=2048, tp_degree=2,
                                   bandwidth_gbs=600, latency_ns=100):
    """
    TP 의 전체 통신 비용 추정
    """
    # Per-layer message size
    # Attention AllReduce: (batch, seq, hidden/tp_degree)
    attn_msg = batch_size * seq_len * (hidden_size // tp_degree) * 4  # FP32 bytes
    
    # MLP AllReduce: same size
    mlp_msg = attn_msg
    
    # Per-layer total message
    msg_per_layer = attn_msg + mlp_msg
    
    # AllReduce cost (ring, 2(P-1) phases)
    allreduce_phases = 2 * (tp_degree - 1)
    bytes_per_phase = msg_per_layer / (tp_degree)  # Each phase: M/P bytes
    
    # Time per AllReduce
    t_ar_per_iter = allreduce_phases * (bytes_per_phase / (bandwidth_gbs * 1e9))
    t_ar_per_iter += allreduce_phases * (latency_ns * 1e-9)  # Latency
    
    # Total per forward+backward (2 passes)
    t_ar_total = 2 * num_layers * t_ar_per_iter * 1000  # ms
    
    # Estimate compute time (rule of thumb: ~0.5-1ms per layer forward+backward)
    t_compute_per_layer = 1.0  # ms, very rough
    t_compute_total = num_layers * t_compute_per_layer * 2 * 1000  # Both passes
    
    efficiency = t_compute_total / (t_compute_total + t_ar_total)
    
    print(f"TP Communication Analysis (TP={tp_degree}, {num_layers} layers):")
    print(f"  Per-layer AllReduce message: {msg_per_layer / 1e6:.1f} MB")
    print(f"  AllReduce time per iteration: {t_ar_per_iter * 1e3:.2f} μs")
    print(f"  Total AllReduce (forward+backward): {t_ar_total:.1f} ms")
    print(f"  Total compute time (estimate): {t_compute_total:.1f} ms")
    print(f"  **Efficiency: {efficiency:.1%}**")
    print()
    
    return efficiency

# Test
for tp in [1, 2, 4, 8]:
    estimate_tp_communication_cost(tp_degree=tp, bandwidth_gbs=600)  # NVLink
    
print("\n--- InfiniBand (25GB/s) ---")
estimate_tp_communication_cost(tp_degree=2, bandwidth_gbs=25)  # IB
estimate_tp_communication_cost(tp_degree=4, bandwidth_gbs=25)
```

### 실험 3 — TP degree 별 scaled efficiency

```python
def tp_efficiency_vs_degree(hidden_size=4096, batch_size=256, seq_len=2048,
                            peak_tflops=312, bandwidth_gbs=600):
    """
    TP degree P 에 따른 efficiency 계산
    """
    print(f"TP Efficiency Analysis")
    print(f"Hidden: {hidden_size}, Batch: {batch_size}, Seq: {seq_len}")
    print(f"Peak TFLOPS: {peak_tflops}, BW: {bandwidth_gbs} GB/s")
    print()
    
    results = []
    
    for tp in [1, 2, 4, 8, 16]:
        # Compute
        ops_per_layer = 10 * batch_size * seq_len * hidden_size
        t_compute = ops_per_layer / (peak_tflops * 1e12) * 1e3  # ms
        
        # Communication
        msg_size = 8 * batch_size * seq_len * hidden_size / tp
        t_ar = 2 * (tp - 1) * msg_size / (bandwidth_gbs * 1e9) * 1e3
        
        efficiency = t_compute / (t_compute + t_ar)
        
        results.append((tp, t_compute, t_ar, efficiency))
        
        print(f"TP={tp:2d}: compute={t_compute:.2f}ms, AR={t_ar:.2f}ms, "
              f"efficiency={efficiency:.1%}")
    
    print()
    return results

# NVLink
print("=== NVLink (600 GB/s) ===")
tp_efficiency_vs_degree(bandwidth_gbs=600)

print("\n=== InfiniBand (25 GB/s) ===")
tp_efficiency_vs_degree(bandwidth_gbs=25)
```

### 실험 4 — Communication-compute overlap simulation

```python
def simulate_overlap_benefit():
    """
    Backward-forward overlap 가 통신 시간을 얼마나 숨길 수 있는지 시뮬레이션
    """
    num_layers = 24
    t_compute_per_layer = 1.0  # ms
    t_ar_per_layer = 0.3  # ms (NVLink, TP=2)
    
    # Without overlap (sequential)
    t_total_seq = num_layers * (t_compute_per_layer + t_ar_per_layer) * 2
    
    # With overlap (backward AR overlaps with next forward compute)
    # Timeline:
    # Layer 0 forward compute + AR
    # Layer 0 backward compute + AR (AR overlaps with Layer 1 forward)
    # Layer 1 forward compute (AR from Layer 0 backward hidden)
    # ...
    
    # Ideally: only first layer 's AR is "stalled", rest are overlapped
    t_total_overlap = num_layers * (t_compute_per_layer + t_ar_per_layer) * 2 - (num_layers - 1) * t_ar_per_layer
    
    saved_time = t_total_seq - t_total_overlap
    percent_saved = saved_time / t_total_seq * 100
    
    print(f"Communication-Compute Overlap Benefit")
    print(f"  Sequential: {t_total_seq:.1f} ms")
    print(f"  With overlap: {t_total_overlap:.1f} ms")
    print(f"  Saved: {saved_time:.1f} ms ({percent_saved:.1f}%)")
    print()

simulate_overlap_benefit()
```

---

## 🔗 실전 활용

### 1. TP degree 결정 공식

```python
def recommend_tp_degree(num_gpus, network_bw_gbs=600, 
                       preferred_pp_degree=2,
                       allow_inter_node=False):
    """
    TP degree 추천
    """
    if allow_inter_node and network_bw_gbs < 100:
        # Inter-node with slow network
        print("Slow inter-node network detected.")
        print("Recommendation: PP-first, minimal TP (TP=1 or 2)")
        return min(2, num_gpus // preferred_pp_degree)
    elif network_bw_gbs > 500:
        # Fast intra-node (NVLink)
        # TP can be as large as num_gpus / 2
        tp = min(8, num_gpus // preferred_pp_degree)
        print(f"Fast network (NVLink). Recommend TP={tp}")
        return tp
    else:
        # Medium network
        tp = min(4, num_gpus // preferred_pp_degree)
        print(f"Medium network. Recommend TP={tp}")
        return tp

# Test
recommend_tp_degree(num_gpus=8, network_bw_gbs=600)  # NVLink
recommend_tp_degree(num_gpus=16, network_bw_gbs=25)  # InfiniBand
```

### 2. Efficiency target 검증

```python
def validate_tp_efficiency(tp_degree, hidden_size, batch_size, seq_len,
                          peak_tflops=312, bandwidth_gbs=600,
                          min_target_efficiency=0.7):
    """
    TP 설정이 효율성 목표를 만족하는지 검증
    """
    # Compute time
    ops = 10 * batch_size * seq_len * hidden_size
    t_compute = ops / (peak_tflops * 1e12)
    
    # Communication time
    msg = 8 * batch_size * seq_len * hidden_size / tp_degree
    t_ar = 2 * (tp_degree - 1) * msg / (bandwidth_gbs * 1e9)
    
    efficiency = t_compute / (t_compute + t_ar)
    
    print(f"TP={tp_degree} Efficiency Check:")
    print(f"  Efficiency: {efficiency:.1%}")
    print(f"  Target: {min_target_efficiency:.1%}")
    
    if efficiency >= min_target_efficiency:
        print(f"  ✓ PASS")
        return True
    else:
        print(f"  ✗ FAIL (reduce TP degree or increase batch size)")
        return False

validate_tp_efficiency(tp_degree=4, hidden_size=4096, batch_size=256, 
                      seq_len=2048, bandwidth_gbs=600)
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **Ring AllReduce 최적 경로** | Tree/butterfly 가 더 빠를 수 있음 (topology 의존) |
| **Message size = hidden/TP** | Gradient 다른 크기 (attention, layer norm) 무시 |
| **Perfect overlap** | 실제로는 일부 synchronization 필요 |
| **Intra-node NVLink** | Multiple NIC 나 PCIe bottleneck 고려 X |
| **FP32 arithmetic** | Mixed precision 은 같은 통신 비용이지만 compute 빨라짐 → efficiency 향상 |

---

## 📌 핵심 정리

$$\boxed{\text{TP Efficiency} = \frac{T_{\text{compute}}}{T_{\text{compute}} + T_{\text{AllReduce}}}}$$

| 네트워크 | TP 적합도 | 추천 TP | 이유 |
|---------|---------|--------|------|
| **NVLink (600 GB/s)** | ✓ 최적 | 4-8 | BW 높음, latency 저 |
| PCIe Gen4 (32 GB/s) | △ 가능 | 2-4 | 제약 있지만 가능 |
| **InfiniBand (25 GB/s)** | ✗ 비추 | 1 | PP 우선 |
| Ethernet (10 GB/s) | ✗ 불가 | 1 | 완전 비추천 |

**Practical formula** (A100, 70B 모델):
$$\text{Recommend TP} = \begin{cases}
8 & \text{if intra-node 8-GPU, NVLink} \\
4 & \text{if 4-GPU NVLink, or inter-node + PP} \\
2 & \text{if inter-node + slow network} \\
1 & \text{if must use InfiniBand for inter-node}
\end{cases}$$

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Ring AllReduce 의 비용 공식 $T = 2(P-1) M/B$ 에서, TP=2 와 TP=4 일 때 message size M 은 어떻게 다른가? 따라서 TP=4 의 AllReduce 시간이 TP=2 대비 몇 배가 되는가?

<details>
<summary>해설</summary>

**Message size** (Ch2-02):
- TP=2: $M_2 = 8bsd / 2 = 4bsd$
- TP=4: $M_4 = 8bsd / 4 = 2bsd$

Message 는 **1/2 감소**!

**AllReduce time**:
- TP=2: $T_2 = 2 \times 1 \times 4bsd / B = 8bsd / B$
- TP=4: $T_4 = 2 \times 3 \times 2bsd / B = 12bsd / B$

Ratio: $T_4 / T_2 = 12/8 = 1.5$

→ TP=4 는 TP=2 대비 AllReduce 시간이 **1.5배** (message size 1/2 감소에도 불구하고, phases 3배)

따라서 TP 증가는 message 감소의 이득보다 **phases 증가의 손실이 더 크다** (P가 클수록). $\square$

</details>

### 문제 2 (심화)

LLaMA 70B 를 8 A100 GPU (intra-node NVLink) 로 학습할 때:
- TP=2, PP=2, DP=2 vs
- TP=4, PP=1, DP=2

어느 구성이 더 빠를까? AllReduce 비용과 PP bubble 을 모두 고려하여 비교하라.

<details>
<summary>해설</summary>

**TP=2, PP=2, DP=2**:
- TP AllReduce: 4/2 = 2 AllReduce per layer (halved message)
- PP bubble: (P-1)/(P+M-1) = 1/(2+M-1) = 1/(M+1) (M = batch size / DP, roughly)
- Estimate: AllReduce time ~30ms, PP bubble ~100ms
- **Total: ~130ms per fwd+backward**

**TP=4, PP=1, DP=2**:
- TP AllReduce: 4/4 = 1 AllReduce per layer (1/4 message), but 3 phases instead of 1
  - Time: 2×3 × (msg/4) / BW = 1.5 × single AR time
- PP bubble: 0 (no pipelining)
- Estimate: AllReduce time ~45ms (higher phases), no bubble
- **Total: ~45ms per fwd+backward** ✓

**결론**: **TP=4, PP=1 이 더 빠름** (PP bubble 제거의 이득이 TP overhead 증가를 상쇄)

실제로 Megatron-LM 은 작은 TP (2-4) + 큰 PP (4-8) 을 선호하는 경향이 있음. $\square$

</details>

### 문제 3 (논문 비평)

Shoeybi et al. (2019) Megatron-LM 은 TP 를 "intra-node" 로만 사용하고, inter-node 는 "data parallelism + parameter server" 로 처리했다. 최신 (2024) DeepSpeed 나 Megatron-DeepSpeed 는 inter-node TP 를 지원한다. 이것이 가능해진 이유는 무엇인가? (hint: 기술 진보, 통신 최적화, PP trade-off)

<details>
<summary>해설</summary>

**2019 시점 (Megatron 원본)**:
- Inter-node InfiniBand 는 25 GB/s → TP efficiency <20%
- PP bubble 을 감수하더라도 PP 가 나음 (overlap 이득)
- 따라서 intra-node TP + inter-node PP + DP

**2024 시점 (DeepSpeed, Megatron-DeepSpeed, Colossal)**:

1. **Hardware upgrade**: Hopper (H100) 의 NVLink upgraded (900 GB/s)
   - 이제 TP inter-node 도 고려 가능

2. **Overlapping techniques**: 
   - Gradient accumulation + async AllReduce
   - Backward-forward computation overlap (Ch6)
   - → AllReduce "hiding" 가능

3. **PP optimization**: 1F1B, Interleaved, Chimera (Ch4)
   - PP bubble ratio 감소: (P-1)/(P+M-1) → M 크면 <10%
   - 하지만 activation memory overhead (Ch6)

4. **3D optimization (Ch7)**:
   - TP + PP + DP + MoE 의 joint optimization
   - TP inter-node 도 가능하면 쓰는 것이 유리 (activation 절감)

**결론**: 기술 진보 (HW + algorithm) 로 inter-node TP 도 가능해졌지만, **여전히 intra-node TP 가 우선** (75%+ efficiency). Inter-node TP 는 특수한 경우 (매우 큰 배치, 높은 BW) 에만 추천. $\square$

</details>

---

<div align="center">

[◀ 이전: 04. Megatron Attention 의 TP 구조](./04-megatron-attention.md) | [📚 README](../README.md) | [다음: Ch4-01. Naive Pipeline 의 Bubble 문제 ▶](../ch4-pipeline-parallel/01-naive-pipeline-bubble.md)

</div>
