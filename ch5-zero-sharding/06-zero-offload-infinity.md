# 06. ZeRO-Offload 과 ZeRO-Infinity

## 🎯 핵심 질문

- ZeRO-Offload (Ren 2021) 는 CPU 메모리를 활용해 GPU 메모리를 얼마나 더 줄일까?
- ZeRO-Infinity (Rajbhandari 2021) 는 NVMe (SSD) 를 사용해 극단적 규모 (40T+) 학습을 가능하게 하는데, PCIe / NVMe bandwidth 는 얼마인가?
- Offload 된 parameter/optimizer state 를 prefetch 해도 latency bottleneck 은 여전한가?
- 실제로 언제 ZeRO-Infinity 를 써야 하는가? (cost-benefit)

---

## 🔍 왜 CPU/NVMe Offloading 이 필요한가

**Bottleneck 분석** (ZeRO-3, 70B, 16 GPU):
- Per-GPU memory: 70 GB (A100 80GB 에 겨우 맞음)
- Activation memory (w/ checkpoint): still 5-10 GB
- **Remaining headroom**: 0-5 GB ← 극한

**더 큰 모델 (175B, 180B) 은?**
- Per-GPU: 175 GB (A100 80GB 의 2배 필요!)

**해결책**:
1. **ZeRO-Offload** (Ren 2021): CPU 메모리로 optimizer state offload
   - GPU 메모리 절감: $(4+K)\psi/N \to (4/N) \psi$
   - CPU 메모리 사용: $K\psi/N$ (느림)

2. **ZeRO-Infinity** (Rajbhandari 2021): NVMe 로 parameters offload
   - GPU 메모리: only gradients + small cache
   - NVMe 메모리: 무제한 (대신 매우 느림)
   - 400B+ 모델도 가능

---

## 📐 수학적 선행 조건

- **Ch5-04 (ZeRO-3)**: Parameter on-demand AllGather
- **Computer Architecture**: CPU-GPU bandwidth (PCIe 32 GB/s), NVMe bandwidth (7 GB/s typical)
- **Memory hierarchy**: GPU > CPU > NVMe (속도는 거꾸로)
- **Prefetch**: asynchronous loading with computation overlap

---

## 📖 직관적 이해

### CPU Offload 의 메모리 구조

```
ZeRO-3 (GPU only):
┌──────────────────────────────┐
│ GPU Memory (80 GB)           │
├──────────────────────────────┤
│ Params (sharded): 2ψ/N       │
│ Grads (sharded):  2ψ/N       │
│ Opt (CPU offload):  K → CPU  │
├──────────────────────────────┤
│ Available for activation: ~5GB
└──────────────────────────────┘

ZeRO-Offload (GPU + CPU):
GPU (80 GB):                     CPU (1 TB typical):
├─ Params: 2ψ/N         GPU    ├─ Master (offload): 4ψ/N
├─ Grads: 2ψ/N          ├─...  ├─ m state: 4ψ/N
│                        │      ├─ v state: 4ψ/N
│ (optimizer on CPU,      │      │
│  copy-in/out)          │      └─ Total: Kψ/N
└─────────────────      CPU
     ~10 GB available (2ψ)
```

### NVMe Offload 의 메모리 계층

```
ZeRO-Infinity (GPU + NVMe):
GPU (80 GB)              CPU RAM              NVMe (SSD)
├─ Gradients: 2ψ/N       │                   │
├─ Cache (param): 2ψ/L   │                   │
│  (1 layer, ~1.75GB)    │                   │
│                        ├─ Prefetch param   ├─ Full params: 2ψ
│                        │  buffer: 2ψ/L    │ (at rest, ~140GB)
│                        │                   │
│ Total: ~10 GB peak     └─ staging: 1-2GB  └─ staging: 2-4GB

Data flow:
  NVMe → (7 GB/s) → CPU → (32 GB/s) → GPU → compute → (32 GB/s) → update on CPU
  ────────────────────────────────────────────────────────────────────────────
                     Critical path: NVMe bandwidth
```

---

## ✏️ 엄밀한 정의

### 정의 6.1 — ZeRO-Offload (Ren 2021)

**Optimizer state offloading**: Master weight, m, v states 를 CPU 메모리로 offload.

**Per-rank GPU memory** (ZeRO-3 + Offload):
$$
M_{\text{GPU}} = \frac{2\psi}{N} + \frac{2\psi}{N} + \text{buffer} = \frac{4\psi}{N} + \epsilon
$$

**Per-rank CPU memory**:
$$
M_{\text{CPU}} = \frac{K\psi}{N} = \frac{12\psi}{N}
$$

**Total**: GPU + CPU = $\frac{16\psi}{N}$ (ZeRO-3 과 동일, 단 CPU 로 shift).

### 정의 6.2 — Optimizer Step with CPU Offload

```python
# 1. AllReduce gradients on GPU
allreduce(g)  # g ∈ GPU, shape (2ψ/N)

# 2. Copy gradient to CPU (PCIe)
g_cpu = g.cpu()  # transfer: 2ψ/N bytes via PCIe

# 3. CPU-side optimizer step
with torch.no_grad():
    m_cpu = β₁ * m_cpu + (1-β₁) * g_cpu
    v_cpu = β₂ * v_cpu + (1-β₂) * g_cpu²
    θ_cpu = θ_cpu - lr * m_cpu / (√v_cpu + ε)

# 4. Copy updated parameters back to GPU (PCIe)
θ_gpu = θ_cpu.cuda()  # transfer: 4ψ/N bytes via PCIe

# 5. AllGather for next forward (if needed)
```

**PCIe bandwidth**: ~32 GB/s (PCIe 4.0) → 2ψ/N + 4ψ/N = 6ψ/N 전송 = ~100 ms per step (70B, 16 GPU).

### 정의 6.3 — ZeRO-Infinity (Rajbhandari 2021)

**Extreme offloading**: Parameters 를 NVMe 로 offload, 필요할 때만 load.

**Per-rank GPU memory** (minimal):
$$
M_{\text{GPU}} = \frac{2\psi}{N} + \frac{2\psi}{L} = \text{gradients} + \text{1-layer param cache}
$$

**Per-rank CPU memory** (prefetch buffer):
$$
M_{\text{CPU}} = \frac{2\psi}{L} + \frac{K\psi}{N} = \text{next-layer prefetch} + \text{opt state}
$$

**Per-rank NVMe storage** (at rest):
$$
M_{\text{NVMe}} = \frac{2\psi}{N} + \text{misc} \approx \text{parameter partition}
$$

### 정의 6.4 — Bandwidth Hierarchy

| Device | Bandwidth | Latency (1 GB) | Use case |
|--------|-----------|----------------|----------|
| GPU HBM | 2000 GB/s | 0.5 ms | fast compute |
| CPU DDR | 100 GB/s | 10 ms | staging buffer |
| PCIe 4.0 | 32 GB/s | 31 ms | GPU-CPU transfer |
| NVMe (PCIe) | 7 GB/s | 143 ms | extreme storage |

---

## 🔬 정리와 증명

### 정리 6.1 — ZeRO-Offload 메모리 감소

$$
\boxed{M_{\text{ZeRO-Offload}} = \frac{4\psi}{N} + \epsilon \quad \text{(GPU only)}}
$$

**Memory savings**:
$$
\Delta M = \frac{(4+K)\psi}{N} - \frac{4\psi}{N} = \frac{K\psi}{N} = \frac{12\psi}{N}
$$

70B, N=16: $\Delta M = 12 \times 70 / 16 = 52.5$ GB → GPU: 70 GB → **17.5 GB** (!) ← 약 4.3배 절감.

**Cost**: PCIe 전송으로 step 당 ~100 ms (70B 기준).

### 정리 6.2 — ZeRO-Infinity 통신 분석

**Per-forward-backward cycle 의 데이터 전송**:

**Forward phase** (layer-by-layer):
- L 번의 NVMe → CPU (param): $L \times \frac{2\psi}{L \cdot N} = \frac{2\psi}{N}$ bytes
- Bandwidth: 7 GB/s (NVMe)
- **Time**: $(70 \text{ GB} / 16) / 7 = 0.625$ GB / 7 = **89 seconds** (!)

**Backward phase**: 동일 (parameter 다시 load).

**Total per epoch** (assume 1000 steps):
- Parameter I/O: $1000 \times 89 = 89000$ seconds = **24.7 hours!**

**직관**: NVMe bandwidth (7 GB/s) 는 compute (A100 1.4 PETAFLOPS) 와 불균형 → I/O bottleneck.

### 정리 6.3 — Prefetch 의 효과

**Asynchronous prefetch** (ZeRO-Infinity):
- Layer i forward 중에 layer i+1 param 을 NVMe 에서 미리 load (CPU buffer 로)
- Layer i+1 forward 가 필요할 때 GPU 로 copy (PCIe, 빠름)

**개선 효과**:
- NVMe latency 를 compute 와 overlap → wall-clock 시간 감소
- Theoretical: 50% speedup (if perfect overlap)
- Actual: 20-30% (due to imperfect overlap)

$\square$.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — ZeRO-Offload vs ZeRO-3 메모리

```python
def offload_memory_comparison():
    """
    ZeRO-3 vs ZeRO-Offload GPU 메모리 비교
    """
    psi = 70  # billions
    N = 16    # GPUs
    
    # ZeRO-3 (all on GPU)
    zero3_gpu = (4 + 12) * psi / N
    
    # ZeRO-Offload (opt on CPU)
    offload_gpu = 4 * psi / N
    offload_cpu = 12 * psi / N
    offload_total = offload_gpu + offload_cpu
    
    print("70B LLaMA, 16 GPUs")
    print("=" * 70)
    print(f"ZeRO-3 (GPU only):   {zero3_gpu:.1f} GB")
    print(f"ZeRO-Offload:")
    print(f"  GPU:               {offload_gpu:.1f} GB  (←  52.5 GB 절감!)")
    print(f"  CPU:               {offload_cpu:.1f} GB")
    print(f"  Total:             {offload_total:.1f} GB  (same as ZeRO-3)")
    print(f"\n  GPU headroom: A100 80GB - {offload_gpu:.1f}GB = {80 - offload_gpu:.1f}GB")
    print(f"               (ZeRO-3: {80 - zero3_gpu:.1f}GB) ← more room for activation")

offload_memory_comparison()
```

### 실험 2 — PCIe 전송 시간 분석

```python
def pcio_transfer_time():
    """
    ZeRO-Offload 의 PCIe 전송 오버헤드
    """
    psi = 70  # billions
    N = 16
    
    # Per-step data transfer
    grad_to_cpu = 2 * psi / N  # GB (gradient copy-down)
    param_to_gpu = 4 * psi / N  # GB (updated param copy-up)
    total_transfer = grad_to_cpu + param_to_gpu
    
    # Bandwidth
    pcie_bw = 32  # GB/s (PCIe 4.0)
    
    # Transfer time
    time_per_step = total_transfer / pcie_bw
    
    print(f"\nZeRO-Offload PCIe Transfer (70B, 16 GPUs)")
    print("=" * 60)
    print(f"Gradient copy-down: {grad_to_cpu:.1f} GB")
    print(f"Param copy-up:      {param_to_gpu:.1f} GB")
    print(f"Total per step:     {total_transfer:.1f} GB")
    print(f"PCIe bandwidth:     {pcie_bw} GB/s")
    print(f"Transfer time:      {time_per_step * 1000:.1f} ms per step")
    print(f"\nCompute time (FP16):  ~50 ms per step (rough)")
    print(f"Overlap possible:    ⚠️  Marginal (PCIe >> compute)")

pcio_transfer_time()
```

### 실험 3 — ZeRO-Infinity NVMe 대역폭 병목

```python
def nvme_bottleneck():
    """
    ZeRO-Infinity 의 NVMe bandwidth 분석
    """
    psi = 70
    N = 16
    L = 80  # layers
    
    # Parameter per layer
    param_per_layer = (2 * psi) / (N * L)  # GB
    
    # NVMe bandwidth (typical SSD)
    nvme_bw_slow = 4  # GB/s (SATA, old)
    nvme_bw_fast = 7  # GB/s (PCIe 4.0 SSD)
    nvme_bw_ultra = 14  # GB/s (PCIe 5.0 SSD, future)
    
    # Time per layer load
    def load_time(bw):
        return param_per_layer / bw
    
    print(f"\nZeRO-Infinity NVMe Bandwidth Analysis (70B, 16 GPUs)")
    print("=" * 70)
    print(f"Parameter per layer: {param_per_layer:.2f} GB (= 70B / (16*80))")
    print(f"Forward: 80 layers × load time")
    print()
    print(f"{'NVMe Type':>20} | {'Bandwidth':>15} | {'Per Layer':>12} | {'Total Epoch (1K step)':>20}")
    print("-" * 70)
    
    for name, bw in [("SATA", nvme_bw_slow), ("PCIe 4.0", nvme_bw_fast), ("PCIe 5.0", nvme_bw_ultra)]:
        per_layer = load_time(bw)
        per_epoch = 1000 * 2 * L * per_layer  # ×2 for forward+backward
        per_epoch_hours = per_epoch / 3600
        print(f"{name:>20} | {bw:>14.1f} GB/s | {per_layer:>10.1f} ms | {per_epoch_hours:>18.1f} hrs")
    
    print(f"\nConclusion: NVMe MUST be PCIe 4.0+ (7+ GB/s) for viability")
    print(f"            PCIe 5.0 SSD (14 GB/s) = 2× faster, but still slow vs GPU compute")

nvme_bottleneck()
```

### 실험 4 — DeepSpeed ZeRO-Offload Config

```python
# ds_config_offload.json
config_offload = {
    "zero_optimization": {
        "stage": 3,
        "offload_param": {
            "device": "cpu",
            "pin_memory": True,  # faster PCIe transfer
        },
        "offload_optimizer": {
            "device": "cpu",
        },
        "overlap_comm": True,
        "contiguous_gradients": True,
    },
    "optimizer": {
        "type": "Adam",
        "params": {
            "lr": 1e-4,
            "betas": [0.9, 0.999],
        }
    },
}

# ZeRO-Infinity (NVMe offload)
config_infinity = {
    "zero_optimization": {
        "stage": 3,
        "offload_param": {
            "device": "nvme",
            "nvme_path": "/mnt/nvme0/deepspeed_offload",
            "buffer_count": 4,  # prefetch buffers
            "buffer_size": 1e9,  # 1GB each
        },
        "offload_optimizer": {
            "device": "nvme",
            "nvme_path": "/mnt/nvme0/deepspeed_offload",
            "buffer_count": 4,
        },
        "overlap_comm": True,
        "async_io": {
            "prefetch_nvme_buffer_size": 1e9,
            "async_write": True,
        },
    },
}

import json
print("ZeRO-Offload Config:")
print(json.dumps(config_offload, indent=2))
```

---

## 🔗 실전 활용

### 1. ZeRO-Offload 선택 기준

| 조건 | 추천 |
|------|------|
| GPU 메모리 <30GB available | ✅ ZeRO-Offload |
| CPU 메모리 ≥ 256GB available | ✅ ZeRO-Offload 가능 |
| PCIe bandwidth ≥ 32 GB/s (PCIe 4.0) | ✅ 최소 조건 |
| Step throughput 중요 | ❌ ~30% 느림 |
| 메모리 극도로 부족 | ✅ 어떻게든 가능 |

### 2. ZeRO-Infinity 선택 기준

| 조건 | 추천 |
|------|------|
| 모델 규모 > GPU 메모리 × rank | ✅ ZeRO-Infinity 필수 |
| 400B+ 모델 (40T+ parameter) | ✅ 유일한 옵션 |
| NVMe bandwidth ≥ 7 GB/s (PCIe 4.0 SSD) | ✅ 최소 조건 |
| Wall-clock time 중요 | ❌ 매우 느림 (10-50× slower) |
| 연구/개발 (cost 무관) | ✅ 탐색용 |
| Production inference | ❌ 불가능 (inference 는 다른 기술) |

### 3. Offload vs Non-Offload Trade-off

| 메트릭 | ZeRO-3 | ZeRO-Offload | ZeRO-Infinity |
|--------|--------|--------------|---------------|
| GPU memory | 70 GB | 17.5 GB | 10 GB |
| Throughput | 100% | ~70% | ~10% |
| Scalability | 70B OK | 175B OK | 400B OK |
| Cost | High (GPU) | Medium (GPU+CPU) | Low? (mostly CPU/NVMe) |

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| CPU memory bandwidth 충분 | Old DDR3 시스템 느림 |
| PCIe bus contention 없음 | NVMe + GPU 동시 I/O bottleneck |
| NVMe SSD 충분 (1 TB+) | Data center NVMe 비용 |
| Prefetch overlap 가능 | 복잡한 compute graph 에서 어려움 |
| No other CPU workload | General-purpose CPU task 와 경합 |

---

## 📌 핵심 정리

$$\boxed{M_{\text{GPU}} = \frac{4\psi}{N} \quad \text{(ZeRO-Offload)}, \quad M_{\text{NVMe}} = \frac{2\psi}{N} \quad \text{(ZeRO-Infinity)}}$$

| 기술 | Per-GPU | Throughput | Max Model | Latency |
|------|---------|-----------|-----------|---------|
| ZeRO-3 | 70 GB | baseline | 70B OK | 1× |
| ZeRO-Offload | 17.5 GB | -30% | 175B OK | 1.3× |
| ZeRO-Infinity | 10 GB | -90% | 400B+ OK | 10-50× |

**결론**:
- ZeRO-Offload: 실용적, 메모리-throughput trade-off 허용 가능
- ZeRO-Infinity: 극단적 scale (400B+) 만 필요, 매우 느림

---

## 🤔 생각해볼 문제

**문제 1** (기초): ZeRO-Offload 에서 optimizer step 을 CPU 에서 하면, GPU 는 무엇을 하고 있는가? (시간 낭비는 아닌가?)

<details>
<summary>해설</summary>

**Timeline**:
1. AllReduce gradient (GPU)
2. Copy grad to CPU (PCIe, ~100 ms)
3. **GPU idle**: CPU optimizer step (~50 ms)
4. Copy param to GPU (PCIe, ~100 ms)
5. **GPU idle**: wait for param
6. Forward/backward next step

**해결 (overlap)**:
- Computation pipeline: 다른 minibatch 나 layer 를 동시에 process?
  - Single GPU 에서는 어려움
  - 여러 forward-backward 를 pipelined 하면 가능 (PP 처럼)

**실제**:
- ZeRO-Offload 는 **sequential** (GPU idle 불가피)
- 따라서 throughput 20-30% 감소

**개선**: GPU computation 을 async 하게 schedule (복잡) $\square$

</details>

**문제 2** (심화): ZeRO-Infinity 에서 prefetch 버퍼를 $L$ 개 (모든 layer 의 future param) 로 두면 어떻게 될까?

<details>
<summary>해설</summary>

**Idea**: 모든 layer 의 parameter 를 미리 NVMe 에서 CPU buffer 로 load → GPU 에서 즉시 사용 가능.

**Memory cost**:
- CPU buffer: $2\psi/N$ (total model, all layers)
- Optimization: NVMe I/O latency hide 완전히

**Problem**:
- CPU buffer 크기: 70B / 16 GPU = 4.4 GB per rank
- 대부분의 system 에서 충분하지만, 매우 큰 모델 (400B+) 에서는 메모리 부족

**Trade-off**:
- Few prefetch buffers: 낮은 CPU 메모리, 높은 NVMe latency
- Many prefetch buffers: 높은 CPU 메모리, 낮은 latency

**Optimal**: 일반적으로 1-2 layer worth 의 prefetch buffer (balance)

$\square$

</details>

**문제 3** (논문 비평): Rajbhandari et al. 2021 (ZeRO-Infinity paper) 는 400B 모델을 10 GPU 에서 학습 가능하다고 했다. 실제로 wall-clock 시간은 몇 시간인가?

<details>
<summary>해설</summary>

**추정**:

400B 모델, 10 GPU (each 80GB), 1 epoch = 1000 steps:
- Per-rank param: 400B / 10 = 40B ≈ 80 GB (memory)
- All on NVMe (7 GB/s PCIe 4.0 SSD)

**Per-forward-backward**:
- Parameter I/O: $2 \times 80 \text{ GB} / 7 = 22.8$ seconds (!)
- Actual compute: ~1 second (A100 throughput)
- **Ratio**: I/O dominated

**1 epoch (1000 steps)**:
- I/O: 1000 × 22.8 = 22,800 seconds = **6.3 hours**
- Total: ~10 hours (with some compute overlap, prefetch)

**Rajbhandari 의 주장**:
- "10 GPU 에서 가능" ✅ (맞음)
- 단, **매우 느림** (DDP with 100 GPU 보다 10배 느림)

**실제 사용**:
- Inference 는 불가능 (too slow)
- Research/development only (cost-benefit 낮음)
- 극도의 메모리 제약 (400B 모델이 어쩔 수 없이 필요한 경우만)

→ **대부분의 경우 충분한 GPU 를 확보하는 게 나음** $\square$

</details>

---

<div align="center">

[◀ 이전: 05. FSDP — PyTorch native](./05-fsdp-pytorch.md) | [📚 README](../README.md) | [다음: Ch6-01. Activation Memory 의 크기 ▶](../ch6-activation-memory/01-activation-memory-size.md)

</div>
