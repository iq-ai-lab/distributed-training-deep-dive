# 04. ZeRO-3 — Parameter Sharding (On-Demand AllGather)

## 🎯 핵심 질문

- ZeRO-2 에서 params (2ψ) 도 sharding 하면 per-GPU 메모리는 정확히 몇 GB 로 축소되는가?
- Forward/backward 시 layer-by-layer AllGather 의 수열은 어떻게 작동하는가?
- "AllGather → use → free" 패턴이 ZeRO-3 의 핵심인데, 실제로는 어떤 메모리 구조인가?
- 70B 를 16 GPU 에서 학습할 때 per-GPU 메모리는? (A100 80GB 에 정말 들어가는가?)

---

## 🔍 왜 Parameter Sharding 이 Large-Scale Training 을 가능하게 하는가

**Bottleneck 분석** (ZeRO-2):
- params (full): **2ψ = 140 GB** (70B 모델)
- grads (sharded): 2ψ/N = 8.75 GB
- opt (sharded): Kψ/N = 52.5 GB
- **Total**: 201.25 GB ← 여전히 큼!

**ZeRO-3 의 핵심 아이디어**: 
- Forward 계산할 layer 직전에만 **해당 layer 의 parameter AllGather**
- 계산 후 즉시 **메모리 free**
- Per-GPU: $(4+K)\psi/N = 70$ GB (70B, N=16) → **A100 80GB 에 딱 맞음!**

→ Large-scale training 의 필수 기술.

---

## 📐 수학적 선행 조건

- **Ch5-03 (ZeRO-2)**: ReduceScatter gradient sharding
- **Ch1-02**: AllGather operation 과 ring topology
- **Transformer architecture**: Layer sequential execution (inference 와 유사 패턴)
- **Memory management**: allocation/deallocation timing

---

## 📖 직관적 이해

### AllGather → Use → Free 패턴

```
ZeRO-2 (전체 forward 전 param AllGather):
GPU 0: [AllGather] → [θ_0|θ_1|θ_2|θ_3] (full) → [forward] → keep until backward
       ────────────────────────────────────────────────────────

ZeRO-3 (layer-by-layer):
GPU 0: [Layer 0]
       [AllGather θ_0] → [θ_0] → [forward (layer 0)] → [free θ_0]
       [Layer 1]
       [AllGather θ_1] → [θ_1] → [forward (layer 1)] → [free θ_1]
       [Layer 2]
       [AllGather θ_2] → [θ_2] → [forward (layer 2)] → [free θ_2]
       ...
       ─────────────────────────────────────────────────────────
       Peak memory: 1 layer parameter 크기 (2ψ/L, L=num_layers)
       vs ZeRO-2: 2ψ (full parameter)
```

### 메모리 그래프

```
ZeRO-2 메모리 사용:
┌─────────────────────────────────────────┐
│ 2ψ (full params, forward 내내 유지)      │ ← bottleneck
│ 2ψ/N (sharded grads)                    │
│ Kψ/N (sharded opt state)                │
└─────────────────────────────────────────┘
Peak: 2ψ + 2ψ/N + Kψ/N

ZeRO-3 메모리 사용:
┌─────────────────────────────────────────┐
│ 2ψ/L (current layer params, AllGather)  │ ← small, freed after use
│ 2ψ/N (sharded grads, accumulated)       │
│ Kψ/N (sharded opt state)                │
└─────────────────────────────────────────┘
Peak: 2ψ/L + 2ψ/N + Kψ/N (L ≈ 80 for 70B)
     = 70B×2/(80 bytes) + 70×2/16 + 70×12/16
     = 1.75 + 8.75 + 52.5 = 63 GB ✓
```

### Forward + Backward 의 AllGather 시퀀스

```
Forward phase (L layers):
  for layer_i in 0..L-1:
    AllGather params[layer_i]   (1.75 GB)
    Compute forward[layer_i]
    Free params[layer_i]
    Save activation[layer_i] (for backward)

Backward phase (역순):
  for layer_i in L-1..0:
    AllGather params[layer_i]   (1.75 GB)
    Use activation[layer_i] (saved in forward)
    Compute backward[layer_i]
    ReduceScatter gradients[layer_i]
    Free params[layer_i]
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — ZeRO-3 Parameter Ownership

**Parameters sharding**: 모든 trainable weights 를 N 등분.

Rank $i$ 가 소유하는 parameter:
$$
\theta_i \in \mathbb{R}^{\psi / N}
$$

**On-demand AllGather**: Forward 직전 + backward 직전에만 전체 parameter 수집:
$$
\theta_{\text{full}} = \text{AllGather}([\theta_0, \theta_1, \ldots, \theta_{N-1}])
$$

즉, rank $i$ 는 대부분의 시간에 **자신의 partition $\theta_i$ 만** 메모리에 유지.

### 정의 4.2 — Per-rank Memory (ZeRO-3)

$$
M_{\text{ZeRO-3}} = \underbrace{\frac{2\psi}{N}}_{\text{own param partition}} + \underbrace{\frac{2\psi}{N}}_{\text{own grad partition}} + \underbrace{\frac{K\psi}{N}}_{\text{own opt state}} + \underbrace{\frac{2\psi}{L}}_{\text{temp AllGather (1 layer)}}
$$

여기서:
- 첫 3항: always-resident
- 마지막 항: temporary (layer forward/backward 중에만)

**Simplified** (temporary 항 무시하면):
$$
M_{\text{ZeRO-3}} \approx \frac{(2+2+K)\psi}{N} = \frac{(4+K)\psi}{N}
$$

### 정의 4.3 — AllGather Timing

**Forward pass**:
```python
for layer_idx in range(num_layers):
    # 1. AllGather current layer's parameters
    params_allgather = allgather_dist(params[layer_idx])  # size: 2ψ/L
    
    # 2. Compute forward
    activation = forward_layer(params_allgather, input)
    
    # 3. Save activation for backward
    activation_cache.append(activation)
    
    # 4. Free AllGather-ed parameters
    free(params_allgather)
    
    # Input to next layer
    input = activation
```

**Backward pass** (역순):
```python
for layer_idx in range(num_layers - 1, -1, -1):
    # 1. AllGather current layer's parameters
    params_allgather = allgather_dist(params[layer_idx])
    
    # 2. Retrieve activation from cache
    activation = activation_cache[layer_idx]
    
    # 3. Compute backward
    grad_input, grad_params = backward_layer(
        params_allgather, activation, grad_output
    )
    
    # 4. ReduceScatter gradients (each rank keeps own partition)
    grad_scatter = reducescatter_dist(grad_params)
    
    # 5. Accumulate to local optimizer state
    opt_state[layer_idx] += grad_scatter
    
    # 6. Free AllGather-ed parameters
    free(params_allgather)
    
    # Output to previous layer
    grad_output = grad_input
```

---

## 🔬 정리와 증명

### 정리 4.1 — ZeRO-3 Per-Rank Memory Formula

$$
\boxed{M_{\text{ZeRO-3}} = \frac{(4+K)\psi}{N} \quad (K = 12, \text{ignoring temp AllGather})}
$$

**증명**:

ZeRO-3 는 **모든 component 를 sharding**:
- Params: $\theta_i$ (rank $i$ 소유), $2\psi/N$ bytes ✓
- Grads: $\bar{g}_i$ (ReduceScatter 후, rank $i$ 소유), $2\psi/N$ bytes ✓
- Opt: $m_i, v_i, \theta_i^{(opt)}$ (rank $i$ 소유), $K\psi/N$ bytes ✓

**Peak memory** (AllGather 중):
$$
M_{\text{peak}} = \frac{2\psi}{N} + \frac{2\psi}{N} + \frac{K\psi}{N} + \frac{2\psi}{L}
$$

여기서 $\frac{2\psi}{L}$ 는 임시 (1 layer parameter, forward 중에만).

**일반적으로 $L \gg N$** (80 layers >> 16 GPU) → 마지막 항 무시 가능 → $(4+K)\psi/N$ $\square$.

### 정리 4.2 — 메모리 개선 비교

| 단계 | Per-GPU Formula | 70B, N=16 (GB) | 감소율 |
|------|-----------------|-----------------|--------|
| ZeRO-0 (DDP) | $16\psi$ | 1120 | baseline |
| ZeRO-1 | $4\psi + K\psi/N$ | 332.5 | 70.4% |
| ZeRO-2 | $2\psi + (2+K)\psi/N$ | 201.25 | 82.0% |
| **ZeRO-3** | $(4+K)\psi/N$ | **70** | **93.8%** |

**$\square$**.

### 정리 4.3 — 통신 vs 메모리 Trade-off

**ZeRO-2** (메모리 충분, 통신 최소화):
- 1회 AllGather params (forward 시작) = $2P$ bytes
- Total: $2P + P = 3P$ (gradient ReduceScatter 포함)

**ZeRO-3** (메모리 최소, 통신 증가):
- L회 AllGather params (layer마다) = $L \times \frac{2P}{L} = 2P$ (총합 동일!)
- Total: **여전히 $\approx 3P$** (communication 변화 없음!)

**직관**: ZeRO-3 의 layer-by-layer AllGather 가 전체 communication 을 증가시키지 않음 → **"free lunch"** 인 것처럼 보임 (실제로는 latency increase).

$\square$.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — ZeRO-3 메모리 계산

```python
def zero3_memory(params_b, dp_degree):
    """
    ZeRO-3: (4+K)ψ/N
    K = 12
    """
    K = 12
    psi = params_b
    N = dp_degree
    
    return (4 + K) * psi / N

# 모든 ZeRO stage 비교
print("ZeRO-{0,1,2,3} Memory Comparison")
print("=" * 110)
print(f"{'Model':>10}  {'DP':>4}  {'ZeRO-0':>12}  {'ZeRO-1':>12}  {'ZeRO-2':>12}  {'ZeRO-3':>12}  {'Savings':>12}")
print("-" * 110)

models = [(7, 8), (13, 16), (70, 16), (175, 64)]
for psi, N in models:
    z0 = 16 * psi
    z1 = 4 * psi + 12 * psi / N
    z2 = 2 * psi + 14 * psi / N
    z3 = zero3_memory(psi, N)
    saving = 100 * (1 - z3 / z0)
    print(f"{psi:>5}B    {N:>3}  {z0:>10.1f}GB  {z1:>10.1f}GB  {z2:>10.1f}GB  {z3:>10.1f}GB  {saving:>9.1f}%")

# 예상:
#     Model   DP   ZeRO-0      ZeRO-1      ZeRO-2      ZeRO-3      Savings
# ─────────────────────────────────────────────────────────────────────
#     7B      8    112.0GB     38.5GB      30.5GB      28.0GB       75.0%
#    13B     16    208.0GB     61.75GB     52.75GB     39.0GB       81.3%
#    70B     16   1120.0GB    332.5GB     201.25GB    70.0GB       93.8%
#   175B     64   2800.0GB    732.8GB     504.3GB    52.5GB        98.1%
```

### 실험 2 — Layer-by-layer AllGather 시뮬레이션

```python
def simulate_zero3_forward(num_layers, param_size_per_layer, activation_size):
    """
    ZeRO-3 forward pass 메모리 timeline.
    각 layer 에서 AllGather → compute → free 수열 추적.
    """
    max_memory = 0
    current_memory = 0
    timeline = []
    
    for layer_idx in range(num_layers):
        # 1. AllGather (peak)
        current_memory += param_size_per_layer
        timeline.append(f"Layer {layer_idx}: AllGather +{param_size_per_layer:.1f}GB (total {current_memory:.1f}GB)")
        max_memory = max(max_memory, current_memory)
        
        # 2. Add activation memory
        current_memory += activation_size
        timeline.append(f"           Save activation +{activation_size:.1f}GB (total {current_memory:.1f}GB)")
        max_memory = max(max_memory, current_memory)
        
        # 3. Free AllGather (keep activation)
        current_memory -= param_size_per_layer
        timeline.append(f"           Free AllGather -{param_size_per_layer:.1f}GB (total {current_memory:.1f}GB)")
    
    return max_memory, current_memory, timeline

# 70B LLaMA (80 layers)
num_layers = 80
param_per_layer = 140 / 80  # 1.75 GB per layer (for 16 GPUs, each has 70B/16 params)
activation = 0.5  # rough estimate, per layer

peak, final, timeline = simulate_zero3_forward(num_layers, param_per_layer, activation)

print(f"\nZeRO-3 Forward Memory Timeline (70B, 16 GPUs):")
print(f"  Peak memory: {peak:.1f} GB")
print(f"  Final memory (before backward): {final:.1f} GB (activations + opt state)")
print(f"\n  Sample steps:")
for line in timeline[:6]:
    print(f"    {line}")
```

### 실험 3 — Communication Comparison (ZeRO-2 vs ZeRO-3)

```python
def communication_overhead(params_b, num_layers, dp_degree, bandwidth_gbps):
    """
    ZeRO-2: AllGather once (2P bytes)
    ZeRO-3: AllGather per layer (2P bytes total, but L times)
    
    Latency overhead: ZeRO-3 has L AllGather calls (higher latency)
    vs ZeRO-2 has 1 AllGather (lower latency).
    """
    P = params_b * 2  # bytes (FP16)
    N = dp_degree
    L = num_layers
    
    # ZeRO-2: 1 AllGather + gradients ReduceScatter
    allgather_zero2 = 2 * (N - 1) * P / N / bandwidth_gbps  # seconds
    reducescatter = (N - 1) * P / N / bandwidth_gbps
    total_zero2 = allgather_zero2 + reducescatter
    
    # ZeRO-3: L AllGathers + gradients ReduceScatter
    # Total bytes same (2P), but L small messages instead of 1 large
    # Ring all-gather per layer: 2(N-1)P/(N*L) bytes per layer
    allgather_per_layer = 2 * (N - 1) * P / (N * L) / bandwidth_gbps
    allgather_zero3 = L * allgather_per_layer  # same total time
    reducescatter = (N - 1) * P / N / bandwidth_gbps
    total_zero3 = allgather_zero3 + reducescatter
    
    print(f"\n70B, 16 GPU, {bandwidth_gbps} GB/s bandwidth:")
    print(f"  ZeRO-2: AllGather {allgather_zero2:.3f}s + ReduceScatter {reducescatter:.3f}s = {total_zero2:.3f}s")
    print(f"  ZeRO-3: {L}x AllGather {allgather_per_layer:.6f}s = {allgather_zero3:.3f}s + ReduceScatter {reducescatter:.3f}s = {total_zero3:.3f}s")
    print(f"  Total time same? {abs(total_zero2 - total_zero3) < 0.01}")
    print(f"\n  BUT: ZeRO-3 has L=80 network round-trips (latency issues!)")
    print(f"       ZeRO-2 has 1 large all-gather + ReduceScatter")

communication_overhead(70, 80, 16, 100)
```

### 실험 4 — FSDP Minimal Example (ZeRO-3 동등)

```python
# PyTorch FSDP = ZeRO-3
# (자세한 코드는 Ch5-05 에서)

def fsdp_memory_profile():
    """
    FSDP 는 PyTorch native 로 ZeRO-3 구현.
    forward/backward 중 parameter 를 dynamically allocate/deallocate.
    """
    config = {
        "sharding_strategy": "FULL_SHARD",  # ZeRO-3
        "cpu_offload": False,
        "backward_prefetch": True,  # prefetch next layer param
        "mixed_precision": {
            "param_dtype": "bfloat16",
            "reduce_dtype": "float32"
        }
    }
    return config
```

---

## 🔗 실전 활용

### 1. ZeRO-3 Config (DeepSpeed)

```json
{
  "zero_optimization": {
    "stage": 3,
    "offload_param": {"device": "none"},
    "offload_optimizer": {"device": "none"},
    "overlap_comm": true,
    "contiguous_gradients": true,
    "sub_group_size": 1000000000
  },
  "gradient_accumulation_steps": 1,
  "train_batch_size": 32,
  "optimizer": {
    "type": "Adam"
  }
}
```

### 2. 언제 ZeRO-3 을 선택할까

| 조건 | 추천 |
|------|------|
| 메모리 극도로 부족 (A100 80GB 에 100B+ 모델) | ✅ ZeRO-3 필수 |
| Compute bandwidth 가 통신보다 큼 | ✅ ZeRO-3 가능 |
| Latency 에 민감 (inference, multi-hop) | ❌ ZeRO-2 권장 |
| Single node (NVLink) | ✅ ZeRO-3 가능 (latency 낮음) |
| Multi-node 저속 네트워크 | ⚠️ ZeRO-3 careful tuning 필요 |

### 3. ZeRO-3 최적화 팁

| 최적화 | 효과 |
|--------|------|
| `backward_prefetch` | 다음 layer param AllGather 를 backward phase 중 미리 시작 |
| `sub_group_size` | AllGather 를 smaller group 으로 나누기 (latency 개선) |
| `gradient_checkpointing` | Activation memory 감소 (Ch6-02) |
| `overlap_comm` | Communication-computation overlap |

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Layer-by-layer AllGather 가능 (sequential architecture) | Residual connection, skip connection 복잡도 증가 |
| Activation memory 가 작음 | 매우 큰 attention head size 는 peak 메모리 증가 |
| AllGather latency 가 무시 가능 | Network latency 높으면 critical (multi-node) |
| 모든 layer 가 같은 크기 | Embedding, output layer 는 다른 크기 (불균형) |

---

## 📌 핵심 정리

$$\boxed{M_{\text{ZeRO-3}} = \frac{(4+K)\psi}{N} = \frac{16\psi}{N} \quad (K=12)}$$

| 모델 | 규모 | DDP (불가능) | ZeRO-3 (A100 80GB) | 필요 GPU |
|------|------|-------------|-------------------|---------|
| 70B | 70B | 1120 GB ❌ | 70 GB ✅ | 16 |
| 175B | 175B | 2800 GB ❌ | 175 GB ✓ | 64 |
| 410B | 410B | 6560 GB ❌ | 410 GB ✓ | 144 |

**핵심**: ZeRO-3 이 없으면 매우 큰 모델 (70B+) 학습 불가능. Layer-by-layer AllGather 로 per-GPU 메모리 를 1/N 로 축소.

---

## 🤔 생각해볼 문제

**문제 1** (기초): ZeRO-3 forward pass 중 layer i 에서 AllGather 한 params 를 "free" 할 수 있는 이유는? (Backward 는 어떻게 되는가?)

<details>
<summary>해설</summary>

**Forward**: 
- Layer i 의 params 를 AllGather → compute → free (다음 layer 로 진행)
- Activation 만 cache 에 저장 (크기 작음, ~MB per layer)

**Backward**: (역순)
- Layer i 의 params 다시 AllGather (second time)
- Cached activation + AllGather-ed params 로 backward compute
- Gradient ReduceScatter (own partition 으로)

→ **Params 는 2번 AllGather** (forward + backward) → 통신 doubled! (이론적 분석에서 무시했던 부분)

하지만 ZeRO-3 design 에서 **backward prefetch** 로 다음 layer param 을 미리 AllGather 하면 overlap 가능 $\square$

</details>

**문제 2** (심화): Residual connection ($x_i = \text{layer}_i(x_{i-1}) + x_{i-1}$) 가 있을 때, ZeRO-3 의 on-demand AllGather 가 복잡해진다. 왜 문제이고, 어떻게 해결하는가?

<details>
<summary>해설</summary>

**문제**:
- Layer i forward: need $\theta_i$ (AllGather)
- Residual: also need $x_{i-1}$ (but already freed memory from layer i-1?)

실제로 는:
- Activation cache 에서 $x_{i-1}$ 을 유지 → residual add 가능
- Parameters 만 free, activation 은 유지

**복잡도**: Transformer 의 **dense residual connections** 때문에 activation memory 가 여전히 상당함.

**해결**:
1. **Activation checkpointing** (Ch6-02): recompute 로 cache 크기 감소
2. **Selective offload**: 일부 activation 을 CPU 로 offload (ZeRO-Infinity, Ch5-06)

→ ZeRO-3 pure parameter sharding 은 activation 크기에 영향 없음. 하지만 residual 때문에 **activation bottleneck** 으로 이동 $\square$

</details>

**문제 3** (논문 비평): Rajbhandari et al. 2020 은 ZeRO-3 의 latency overhead 가 "30% 이내" 라고 했다. 실제 70B 모델에서 NVLink-3 vs 1Gbps Ethernet 일 때 overhead 는 다른가?

<details>
<summary>해설</summary>

**Latency analysis**:

70B, 16 GPU, 80 layers:
- Per-layer AllGather: 140B/80 = 1.75B params × 2 bytes = 3.5 GB

**NVLink-3 (intra-node, ~900 GB/s)**:
- AllGather ring: $2(N-1) \times 3.5B / N = 12 \times 3.5B / 16 = 2.625$ GB
- Time: 2.625 GB / 900 GB/s = **2.9 ms**
- 80 layers: 80 × 2.9 ms = **232 ms** (one pass)

**1 Gbps Ethernet (multi-node, ~125 MB/s)**:
- Time per layer: 3.5 GB / 125 MB/s = **28 sec** (!!)
- 80 layers: **2240 seconds** (catastrophic!)

**결론**:
- ZeRO-3 은 **NVLink 또는 high-speed InfiniBand 필수**
- 일반 Ethernet 에서는 barely feasible (massive latency)
- Rajbhandari 의 "30% overhead" 는 **high-bandwidth 환경** 가정

→ **Multi-node 학습 시 ZeRO-3 은 throughput 감소 가능성 높음** $\square$

</details>

---

<div align="center">

[◀ 이전: 03. ZeRO-2 Gradient Sharding](./03-zero-2-grad-shard.md) | [📚 README](../README.md) | [다음: 05. FSDP — PyTorch native ▶](./05-fsdp-pytorch.md)

</div>
