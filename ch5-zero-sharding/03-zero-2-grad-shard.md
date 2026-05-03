# 03. ZeRO-2 — Gradient Sharding

## 🎯 핵심 질문

- ZeRO-1 에서 per-rank 메모리 (4ψ + Kψ/N) 에서 gradient 도 sharding 하면 얼마나 감소하는가?
- ReduceScatter 는 AllReduce 보다 통신량이 적은가? (아니면 같은가?)
- Gradient 가 sharded 일 때, 각 rank 는 자신의 gradient partition 만 optimizer update 에 사용하는가?
- ZeRO-2 의 memory breakdown: 2ψ (params, full) + 2ψ/N (grads, sharded) + Kψ/N (opt, sharded) 의 정확한 의미는?

---

## 🔍 왜 Gradient Sharding 이 ZeRO-2 의 핵심인가

**Observation from ZeRO-1**:
- Gradients 도 **전체 replica** (2ψ bytes)
- Optimizer state 보다 **작지만 여전히 상당함** (params 2ψ와 동일)

**Key idea**: Gradient 는 AllReduce 를 통해 **어차피 rank 간 통신** → ReduceScatter 로 바꾸면 각 rank 는 **자신의 partition 만** 유지 가능.

**메모리 개선** (70B, N=16):
- ZeRO-1: 4ψ + Kψ/N = 280 + 52.5 = 332.5 GB
- ZeRO-2: 2ψ + (2+K)ψ/N = 140 + (14 × 70)/16 = 140 + 61.25 = **201.25 GB** (약 40% 더 감소!)

---

## 📐 수학적 선행 조건

- **Ch1-02**: AllReduce vs ReduceScatter 의 정의, ring topology
- **Ch5-02 (ZeRO-1)**: Per-rank partition concept
- **Linear Algebra**: Reduce operation 의 분산 계산
- **Communication**: 2-phase ring (scatter-reduce + reduce-scatter)

---

## 📖 직관적 이해

### ReduceScatter 의 아이디어

```
ZeRO-1 (AllReduce):
  Rank 0: g_0 + g_1 + g_2 + g_3  (summed gradient, full)
  Rank 1: g_0 + g_1 + g_2 + g_3  (summed gradient, full) ← 낭비!
  Rank 2: g_0 + g_1 + g_2 + g_3  (summed gradient, full) ← 낭비!
  Rank 3: g_0 + g_1 + g_2 + g_3  (summed gradient, full) ← 낭비!
         ─────────────────────── ─────────────────────
         모든 rank 이 full copy (2ψ bytes each)

ZeRO-2 (ReduceScatter):
  Rank 0: (g_0 + g_1 + g_2 + g_3)[0]  (partition 0 만)
  Rank 1: (g_0 + g_1 + g_2 + g_3)[1]  (partition 1 만)
  Rank 2: (g_0 + g_1 + g_2 + g_3)[2]  (partition 2 만)
  Rank 3: (g_0 + g_1 + g_2 + g_3)[3]  (partition 3 만)
         ─────────────────────── ────────────────
         각 rank 이 자신의 partition (2ψ/N bytes each)
```

### 메모리 레이아웃 비교

```
ZeRO-1 메모리:
┌─────────────────────────────────────────┐
│ Params (FP16, full)      : [θ_0|θ_1|...] │
│ Gradients (FP16, full)   : [∂L_0|∂L_1|...] │ ← 2ψ
│ Opt State (sharded)      : [m_0|v_0|...]  │ ← Kψ/N
└─────────────────────────────────────────┘
Per-rank: 4ψ + Kψ/N

ZeRO-2 메모리:
┌─────────────────────────────────────────┐
│ Params (FP16, full)      : [θ_0|θ_1|...] │
│ Gradients (FP16, sharded): [∂L_0]        │ ← 2ψ/N (rank 0 only)
│ Opt State (sharded)      : [m_0|v_0]     │ ← Kψ/N (rank 0 only)
└─────────────────────────────────────────┘
Per-rank: 2ψ + 2ψ/N + Kψ/N = 2ψ + (2+K)ψ/N
```

### 그림: ZeRO-2 의 통신 흐름

```
Step 1: Local backward (모두 동일, gradient 계산)
  모든 rank: ∂L/∂θ (full, FP16)

Step 2: ReduceScatter (rank 이 자신의 partition 만 유지)
  Phase 1 (Scatter-Reduce): 각 step 에서 다른 rank 의 gradient 수집+합산
  Phase 2 (Reduce-Scatter): 결과를 분산 (각 rank 이 자신의 partition 수신)

  After ReduceScatter:
    Rank 0: ∂L̄/∂θ_0 (partition 0, summed)
    Rank 1: ∂L̄/∂θ_1 (partition 1, summed)
    ...

Step 3: Local optimizer step (rank 별로, 작은 gradient)
  각 rank: Adam(m_i, v_i, master_i) ← ∂L̄/∂θ_i (Kψ/N + 2ψ/N 만 필요)

Step 4: AllGather parameters (forward 준비)
  모든 rank: [θ_0|θ_1|...] (full model)
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — ReduceScatter Operation

**AllReduce** (ring):
$$
\text{AllReduce}([x_0, x_1, \ldots, x_{N-1}]) \to \text{all receive } \sum_j x_j
$$

**ReduceScatter** (ring):
$$
\text{ReduceScatter}([x_0, x_1, \ldots, x_{N-1}]) \to \text{rank } i \text{ receives } (\sum_j x_j)[i]
$$

즉, rank $i$ 는 **summed result 의 partition $i$ 만** 수신.

### 정의 3.2 — ZeRO-2 Per-rank Memory

$$
M_{\text{ZeRO-2}} = \underbrace{2\psi}_{\text{FP16 params (full)}} + \underbrace{\frac{2\psi}{N}}_{\text{FP16 grads (sharded)}} + \underbrace{\frac{K\psi}{N}}_{\text{opt state (sharded)}}
$$

**분해**:
- Params: full replica (forward 에 필요)
- Grads: sharded by ReduceScatter
- Opt: sharded (ZeRO-1 과 동일)

### 정의 3.3 — Gradient Flow in ZeRO-2

**Backward phase**:
1. Compute local gradients: $g_i^{(local)} = \partial L / \partial \theta$ (full, FP16)

**Reduce phase**:
2. ReduceScatter: $\bar{g}_i = \text{ReduceScatter}(g_0^{(local)}, g_1^{(local)}, \ldots)$
   - Rank $i$ 수신: $\bar{g}_i = \sum_{\text{rank } j} g_i^{(local)}|_j$ (partition $i$ 만)

**Optimizer phase**:
3. Local update: Rank $i$ 는 $\bar{g}_i$ 와 $m_i, v_i$ 로 $\theta_i^{(opt)}$ update

---

## 🔬 정리와 증명

### 정리 3.1 — ZeRO-2 vs ZeRO-1 메모리

$$
\boxed{M_{\text{ZeRO-2}} = 2\psi + \frac{(2+K)\psi}{N} \quad \text{vs} \quad M_{\text{ZeRO-1}} = 4\psi + \frac{K\psi}{N}}
$$

**메모리 절감**:
$$
\Delta M = M_{\text{ZeRO-1}} - M_{\text{ZeRO-2}} = 2\psi - \frac{2\psi}{N} = 2\psi \left(1 - \frac{1}{N}\right) = \frac{2(N-1)\psi}{N}
$$

70B, N=16: $\Delta M = 2 \times 70 \times (16-1)/16 = 131.25$ GB 감소 $\square$.

### 정리 3.2 — Communication Cost (AllReduce vs ReduceScatter)

**Ring AllReduce** (2-phase):
- Scatter-reduce: $(N-1) \times P/N$ bytes
- All-gather: $(N-1) \times P/N$ bytes
- **Total**: $2(N-1)P/N$ bytes

**Ring ReduceScatter** (1-phase):
- Scatter-reduce: $(N-1) \times P/N$ bytes
- **Total**: $(N-1)P/N$ bytes

**비교**:
- AllReduce: $2(N-1)P/N$ bytes
- ReduceScatter: $(N-1)P/N$ bytes
- **Difference**: ReduceScatter 는 AllReduce 의 절반!

**직관**: ReduceScatter 는 all-gather phase 를 생략 (각 rank 이 자신의 partition 만 필요).

$\square$.

### 정리 3.3 — ZeRO-2 통신 총량

Per training step:
1. **ReduceScatter gradients**: $(N-1)P/N$ bytes (ring)
2. **AllGather parameters**: $2(N-1)P/N$ bytes (ring)

**Total**: $3(N-1)P/N$ bytes per step ≈ 3P for large N.

**비교**:
- ZeRO-0 (DDP): AllReduce params 만 = $2(N-1)P/N$ bytes ≈ 2P
- ZeRO-1: AllReduce grads + AllGather params = $2 \times 2(N-1)P/N$ ≈ 4P
- ZeRO-2: ReduceScatter grads + AllGather params = $3(N-1)P/N$ ≈ 3P

**결론**: ZeRO-1 → ZeRO-2 통신 감소 (4P → 3P), 메모리는 매우 감소 (2ψ 절감) $\square$.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — ZeRO-2 메모리 계산

```python
def zero2_memory(params_b, dp_degree):
    """
    ZeRO-2: 2ψ + (2+K)ψ/N
    K = 12
    """
    K = 12
    psi = params_b
    N = dp_degree
    
    params_full = 2 * psi
    grads_sharded = 2 * psi / N
    opt_sharded = K * psi / N
    
    return params_full + grads_sharded + opt_sharded

# 비교
print("ZeRO-2 vs ZeRO-1 메모리 비교")
print("=" * 90)
print(f"{'Model':>10}  {'DP':>4}  {'ZeRO-1':>12}  {'ZeRO-2':>12}  {'절감':>12}  {'절감%':>10}")
print("-" * 90)

models = [(7, 8), (13, 16), (70, 16), (175, 64)]
for psi, N in models:
    z1 = 4 * psi + 12 * psi / N
    z2 = zero2_memory(psi, N)
    diff = z1 - z2
    pct = 100 * diff / z1
    print(f"{psi:>5}B    {N:>3}  {z1:>10.1f} GB  {z2:>10.1f} GB  {diff:>10.1f} GB  {pct:>8.1f}%")

# 예상:
#     Model   DP   ZeRO-1      ZeRO-2      절감        절감%
# ──────────────────────────────────────────────────────────
#     7B      8   38.5 GB    30.5 GB    8.0 GB        20.8%
#    13B     16   61.75GB    52.75GB    9.0 GB        14.6%
#    70B     16  332.5 GB    201.25GB  131.25GB       39.5%
#   175B     64  732.8 GB    504.3 GB  228.5 GB       31.2%
```

### 실험 2 — ReduceScatter 통신 분석

```python
def communication_comparison():
    """
    AllReduce vs ReduceScatter 통신량 비교
    """
    psi = 70  # billions
    P = psi * 1e9 * 2  # bytes (FP16)
    N = 16
    
    allreduce_bytes = 2 * (N - 1) * P / N
    reducescatter_bytes = (N - 1) * P / N
    allgather_bytes = 2 * (N - 1) * P / N
    
    print(f"\n70B, N=16 GPU, per step:")
    print(f"  AllReduce (gradients): {allreduce_bytes / 1e9:.1f} GB")
    print(f"  ReduceScatter (gradients): {reducescatter_bytes / 1e9:.1f} GB")
    print(f"  AllGather (parameters): {allgather_bytes / 1e9:.1f} GB")
    print(f"\n  ZeRO-1 total (AllReduce + AllGather): {(allreduce_bytes + allgather_bytes) / 1e9:.1f} GB")
    print(f"  ZeRO-2 total (ReduceScatter + AllGather): {(reducescatter_bytes + allgather_bytes) / 1e9:.1f} GB")
    print(f"  Reduction: {(allreduce_bytes - reducescatter_bytes) / 1e9:.1f} GB (~{100*(allreduce_bytes - reducescatter_bytes)/allreduce_bytes:.1f}%)")
```

### 실험 3 — Gradient 분산 시뮬레이션

```python
def simulate_reducescatter(gradients, N):
    """
    ReduceScatter 시뮬레이션.
    gradients: (N, P/N) shaped array, 각 rank 의 local gradient
    returns: (N, P/N) 각 rank 에서 received summed gradient partition
    """
    P_local = gradients.shape[1]
    summed = np.zeros_like(gradients)
    
    # Ring ReduceScatter (간소화)
    for rank in range(N):
        summed[rank] = gradients.sum(axis=0)  # 모든 rank 의 gradient 합산
    
    # 실제 ring 에서는 각 rank 이 자신의 partition 만 수신
    # (여기서는 모두 같은 "summed" 를 가진다고 가정, 분산 로직 생략)
    
    return summed

# 예시
N = 4
P_local = 100
gradients = np.random.randn(N, P_local)  # 각 rank 의 local gradient

print(f"\nReduceScatter simulation (N={N} ranks, P/N={P_local} per partition):")
print(f"  Before ReduceScatter:")
print(f"    Rank 0 gradient norm: {np.linalg.norm(gradients[0]):.4f}")
print(f"    Rank 1 gradient norm: {np.linalg.norm(gradients[1]):.4f}")

summed = simulate_reducescatter(gradients, N)
print(f"  After ReduceScatter (모든 gradient 합산):")
print(f"    Rank 0 receives: {np.linalg.norm(summed[0]):.4f}")
print(f"    (실제로는 rank 0 이 partition 0 만 수신, 크기는 1/{N})")
```

### 실험 4 — DeepSpeed ZeRO-2 Config 예시

```python
# ds_config_zero2.json
config_zero2 = {
    "zero_optimization": {
        "stage": 2,
        "contiguous_gradients": True,
        "overlap_comm": True,
        "reduce_scatter": True,
        "allgather_partitions": True,
        "offload_optimizer": {
            "device": "none"
        }
    },
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 1e-4,
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 1e-2
        }
    },
    "train_batch_size": 32,
    "gradient_accumulation_steps": 1
}

import json
print("\nDeepSpeed ZeRO-2 Config:")
print(json.dumps(config_zero2, indent=2))
```

---

## 🔗 실전 활용

### 1. ZeRO-2 를 언제 선택할까

| 시나리오 | 추천 |
|--------|------|
| 메모리 부족 (DDP 로 안 됨) 하지만 통신 bandwidth 충분 | ✅ ZeRO-2 |
| Forward 계산이 빠른 경우 (dense layer) | ✅ ZeRO-2 (AllGather overhead 상대적 낮음) |
| AllGather latency 에 민감 (sparse layer) | ❌ ZeRO-3 권장 |
| Single-node multi-GPU (NVLink) | ✅ ZeRO-2 가능 |
| Multi-node 저속 네트워크 | ❌ ZeRO-2 부적합, ZeRO-3 더 나음 |

### 2. ZeRO-1 vs ZeRO-2 선택 가이드

| 항목 | ZeRO-1 | ZeRO-2 |
|------|--------|--------|
| 메모리 | 4ψ + Kψ/N | 2ψ + (2+K)ψ/N |
| 통신 | 4P bytes | 3P bytes |
| Forward 준비 | AllGather (빠름) | AllGather (빠름) |
| 구현 | Medium | Medium |
| **추천**: 메모리 여유있음 | ✅ | |
| **추천**: 메모리 여유 적음 | | ✅ |

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Gradient summation 이 정확 (floating point precision) | FP16 accumulation 시 오차 가능 |
| ReduceScatter 가 완벽한 ring topology | Tree topology 는 다른 비용 |
| AllGather 와 compute 의 perfect overlap | 실제로 stalling 가능 |
| Parameter 가 정확히 N 등분 | Embedding, Layer norm 은 불균형 |

---

## 📌 핵심 정리

$$\boxed{M_{\text{ZeRO-2}} = 2\psi + \frac{(2+K)\psi}{N}}$$

| 메트릭 | ZeRO-0 (DDP) | ZeRO-1 | ZeRO-2 |
|-------|--------|--------|---------|
| Per-GPU | 16ψ | 4ψ + Kψ/N | 2ψ + (2+K)ψ/N |
| 70B, N=16 | 1120 GB | 332.5 GB | 201.25 GB |
| 통신 | 2P | 4P | 3P |

**핵심**: Gradient sharding 으로 메모리 추가 절감 (2ψ → 2ψ/N) + 통신 감소 (4P → 3P).

---

## 🤔 생각해볼 문제

**문제 1** (기초): ReduceScatter 를 ring 으로 구현할 때, allreduce 의 phase 2 (all-gather) 를 "제거" 할 수 있는 이유는?

<details>
<summary>해설</summary>

**AllReduce 는 2-phase**:
1. Scatter-reduce: $(N-1)$ steps, 각 rank 이 다른 rank 의 data collect + sum
2. All-gather: $(N-1)$ steps, summed result 를 모든 rank 으로 broadcast

**ReduceScatter 는 1-phase**:
- Scatter-reduce phase 만 → 각 rank 이 자신의 partition 이 summed 되면 수신 후 종료

**이유**: 
- AllReduce: 모든 rank 이 **entire summed result** 필요
- ReduceScatter: 각 rank 이 **자신의 partition 만** 필요

따라서 all-gather 불필요 → ring 의 2번째 phase 생략 가능 $\square$

</details>

**문제 2** (심화): ZeRO-2 에서 forward pass 를 할 때, parameter 는 여전히 full replica 가 필요하다. 그렇다면 parameter 도 sharding 하면 어떻게 될까? (미리보기: ZeRO-3)

<details>
<summary>해설</summary>

**ZeRO-2: 2ψ (full params) + 2ψ/N (sharded grads) + Kψ/N (sharded opt)**

만약 parameters 도 sharding:
$$
\text{ZeRO-3}: \frac{2\psi}{N} \text{(sharded params)} + \frac{2\psi}{N} \text{(sharded grads)} + \frac{K\psi}{N} \text{(sharded opt)}
$$

**메모리 개선**: $2\psi$ 추가 절감 (70B, N=16 에서 +140 GB 절감).

**대가**: Forward pass 에서 layer-by-layer AllGather 필요 → compute-communication tradeoff.

→ **Ch5-04 에서 자세히 다룸** $\square$

</details>

**문제 3** (논문 비평): Rajbhandari et al. 2020 은 ZeRO-2 가 "가장 실용적" 이라고 했다. 지금 (2026) 기준으로 ZeRO-2 가 여전히 가장 많이 쓰이는가?

<details>
<summary>해설</summary>

**실제 사용 현황**:
- **PyTorch FSDP** (ZeRO-3 동등): Meta LLaMA-2 학습, 현재 standard
- **DeepSpeed ZeRO-2**: 여전히 popular, bandwidth 충분한 환경에서 선호
- **DeepSpeed ZeRO-3**: 메모리 극도로 부족할 때

**Rajbhandari 의 의도**:
- "제약 조건 (메모리) 과 오버헤드 (통신) 의 sweet spot"
- 2020 년 기준, 실제 클러스터에서 ZeRO-3 의 AllGather 오버헤드가 excessive 했음

**현재 (2026)**:
- **Transformer 최적화** (FlashAttention, fused kernels) 로 compute 매우 빨라짐
- → AllGather overhead 상대적으로 감소
- → ZeRO-3 (FSDP) 이 더 매력적

**결론**: 기술 진화로 ZeRO-2 의 "sweet spot" 이 ZeRO-3 으로 이동 $\square$

</details>

---

<div align="center">

[◀ 이전: 02. ZeRO-1 Optimizer State Sharding](./02-zero-1-optimizer-shard.md) | [📚 README](../README.md) | [다음: 04. ZeRO-3 Parameter Sharding ▶](./04-zero-3-param-shard.md)

</div>
