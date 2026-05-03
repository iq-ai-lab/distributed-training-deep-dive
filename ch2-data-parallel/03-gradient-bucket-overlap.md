# 03. Gradient Bucket 과 Overlap

## 🎯 핵심 질문

- PyTorch DDP 의 gradient bucket 이 layer-reverse 순서로 구성되는 이유는 무엇인가?
- Backward computation 과 AllReduce communication 을 overlap 시키면 실제로 얼마나 빠른가?
- `bucket_cap_mb` (default 25MB) 의 latency vs throughput trade-off 는?
- NCCL stream 과 compute stream 을 분리하는 것이 왜 중요한가?
- Profile timeline 에서 AllReduce 의 동시성을 어떻게 확인하는가?

---

## 🔍 왜 이 최적화가 분산 학습을 실제로 빠르게 하는가

Synchronous DP 의 bottleneck 은 **AllReduce communication 의 대기 시간** 입니다. 그러나 PyTorch 는 다음 기법으로 이를 가린다:

1. **Layer-Reverse Bucket Ordering** — Backward 중 먼저 완료된 layer 의 gradient 부터 AllReduce 시작
2. **Communication-Computation Overlap** — AllReduce 진행 중 다음 layer 의 backward computation 계속
3. **NCCL Stream Separation** — Compute stream (backward) 과 communication stream (AllReduce) 을 async 로 실행

이 기법이 없으면 AllReduce 는 모든 gradient 계산이 끝날 때까지 기다려야 하고, 추가 latency 가 막대합니다. 결과: **communication 이 computation 에 overlap 되어 벽시계 시간이 전체 backward + 일부 communication 만큼** 이 됩니다.

---

## 📐 수학적 선행 조건

- **Ch2-01, 02**: Data Parallelism, DDP API
- **Ch1-02**: AllReduce 알고리즘 (ring, tree)
- **PyTorch CUDA**: Stream, async kernel launch
- (선택) NVIDIA profiling tools (nsys, Nsight Systems)

---

## 📖 직관적 이해

### 문제: 순차적 AllReduce

```
[Backward Phase]
Layer 3: compute grad ──┐
Layer 2: compute grad ──┤
Layer 1: compute grad ──┤
Layer 0: compute grad ──┤
                        ▼
                  AllReduce (blocking)
                        │
                   Wait, wait, wait...
                        ▼
                  [Optimizer Step]
```

**문제**: Layer 3 의 gradient 가 준비되었어도 Layer 0 까지 기다려야 함 → N-1 개 layer 의 compute 가 overlap 될 수 없음.

### 해결책: Layer-Reverse Bucket + Async AllReduce

```
[Backward Phase]
Layer 3: compute ──────┐  (먼저 완료)
                       ├─► Bucket 0 ──► AllReduce (async) ──┐
Layer 2: compute ──────┘                                    │
                       ┐                                    │
Layer 1: compute ──────┤  (동시에 진행)                     │
                       └─► Bucket 1 ──► AllReduce (async) ──┤
Layer 0: compute ──────┐                                    │
                       └─► Bucket 2 ──► AllReduce (async) ──┘
                       
[Timeline]
Time →
Compute (L3, L2, L1)  ┃ Compute (L0)  ┃
AllReduce (Bucket 0)  ┃ AllReduce (B1) ┃ AllReduce (B2)
```

**이점**: Compute 와 AllReduce 가 pipeline → 총 시간 ≈ backward + 일부 AllReduce.

### 그림: Bucket 구성 예시 (4-layer MLP)

```
Model (forward 순서):
  Layer 0 (input layer)   ──┐
  Layer 1                 ──┤
  Layer 2                 ──┤
  Layer 3 (output layer)  ──┘

Backward 순서: L3 → L2 → L1 → L0

Bucket (layer-reverse):
  Bucket 0: Layer 3 params (먼저 ready)
  Bucket 1: Layer 2 params
  Bucket 2: Layer 1 params
  Bucket 3: Layer 0 params (나중에 ready)

AllReduce trigger:
  When Bucket 0 is full → AllReduce immediately
  When Bucket 1 is full → AllReduce immediately (동시 진행)
  ...
```

---

## ✏️ 엄밀한 정의

### 정의 2.7 — Gradient Bucket

Gradient bucket $B_j$ 는 forward pass 역순의 layer 그룹:

$$B_j = \{\text{parameters of layer } L_{n-1-j}, L_{n-2-j}, \ldots\}$$

각 bucket 의 총 크기: $\leq \text{bucket\_cap\_mb}$ (bytes).

### 정의 2.8 — Async AllReduce with Stream Separation

**Compute stream** $S_\text{compute}$: backward kernel 실행
**Communication stream** $S_\text{comm}$: AllReduce kernel 실행

Synchronization point: `S_\text{compute}.wait_stream(S_\text{comm})` (gradient 필요 시).

### 정의 2.9 — Overlap Efficiency

$$\eta_\text{overlap} = \frac{\min(T_\text{compute}, T_\text{comm})}{T_\text{compute} + T_\text{comm}}$$

값이 클수록 good overlap:
- $\eta = 0$: No overlap (sequential)
- $\eta = 0.5$: Perfect overlap
- $\eta = 1$: Impossible (one dominates completely)

---

## 🔬 정리와 증명

### 정리 2.7 (Layer-Reverse Bucket 의 최적성)

**정리**. Forward 순서의 layer $L_0, L_1, \ldots, L_{n-1}$ 에 대해, backward 는 역순 $L_{n-1}, \ldots, L_1, L_0$ 으로 진행된다. 따라서 gradient bucket 을 layer-reverse 로 구성하면, $j$-번째 bucket 이 complete 될 때 $(j+1)$-번째 layer 의 backward 도 시작 가능하다. 이는 earliest-possible AllReduce trigger 를 보장한다.

**증명 sketch**: 
- Backward chain rule: $\frac{\partial L}{\partial L_i} = \frac{\partial L}{\partial L_{i+1}} \cdot \frac{\partial L_{i+1}}{\partial L_i}$
- Layer $L_{n-1}$ 의 gradient 를 계산하려면 loss 의 partial derivative 만 필요 (이미 알려짐)
- Layer $L_i$ 의 gradient 를 계산하려면 layer $L_{i+1}$ 의 partial derivatives 필요 (dependency 있음)
- Backward 진행 순서가 strictly $n-1 \to n-2 \to \cdots \to 0$ 이므로, bucket $B_j$ (layer $L_{n-1-j}$) 는 $L_{n-1}, \ldots, L_{n-j}$ 의 backward 가 **완료된 후 정확히 ready** 된다.
- 따라서 layer-reverse 순서가 earliest-ready bucket ordering $\square$

### 정리 2.8 (AllReduce-Backward Overlap 의 시간 복잡도)

$N$ 개 GPU, 모델 크기 $\psi$, backward time per layer $t_\text{layer}$, AllReduce throughput $B_\text{allreduce}$ 라 하자.

**순차 (no overlap)**:
$$T_\text{seq} = n \cdot t_\text{layer} + \frac{\psi}{B_\text{allreduce}}$$

**Layer-reverse bucket overlap (bucket capacity $c$)**:
- 각 bucket 의 AllReduce time: $t_\text{allreduce}(c) = \frac{c}{B_\text{allreduce}}$
- Backward layers: $n$
- Buckets: $\lceil \psi / c \rceil$

In best case (AllReduce 가 완전히 overlap):
$$T_\text{overlap} \approx n \cdot t_\text{layer} + t_\text{allreduce}(\text{last bucket})$$

Gain:
$$\text{Speedup} = \frac{T_\text{seq}}{T_\text{overlap}} \approx \frac{n \cdot t_\text{layer} + \psi/B}{n \cdot t_\text{layer}} \approx 1 + \frac{\psi}{n \cdot t_\text{layer} \cdot B}$$

**증명 sketch**: Ring AllReduce 는 $2(N-1)/N$ 배 bandwidth-optimal. Bucket capacity $c$ 를 증가시키면 AllReduce 시간 증가하지만 bucket 수 감소. Optimal $c$ 는 last bucket 의 AllReduce 가 마지막 layer 의 backward 와 정확히 align 될 때 $\square$

### 정리 2.9 (bucket_cap_mb 의 Trade-off)

| $\text{bucket\_cap\_mb}$ | 특성 |
|---------|---------|
| 작음 (1-5 MB) | Many buckets (overhead 커짐), AllReduce finalize cost 높음 |
| 중간 (25 MB, default) | Good balance, most models 적합 |
| 큼 (100+ MB) | Few buckets, 초반 layer 들의 AllReduce 가 대기함, overlap 감소 |

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Bucket Configuration 확인

```python
import torch
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

# Model
model = nn.Sequential(
    nn.Linear(1000, 500),   # Layer 0: 1000*500*4 = 2MB (FP32)
    nn.Linear(500, 500),    # Layer 1: 500*500*4 = 1MB
    nn.Linear(500, 100),    # Layer 2: 500*100*4 = 0.2MB
    nn.Linear(100, 10)      # Layer 3: 100*10*4 = 0.04MB
)

# DDP with bucket_cap_mb setting
ddp_model = DDP(
    model,
    device_ids=[0],
    bucket_cap_mb=25  # default
)

# Bucket 확인 (internal)
print("DDP Bucket capacity: 25 MB")
print("Model parameters:")
total_size = 0
for i, layer in enumerate(model):
    if isinstance(layer, nn.Linear):
        param_size = layer.weight.numel() * 4 / 1024 / 1024  # MB
        total_size += param_size
        print(f"  Layer {i}: {param_size:.2f} MB")

print(f"Total: {total_size:.2f} MB")
print(f"Expected buckets: {total_size / 25:.1f}")
```

### 실험 2 — Backward with AllReduce Hook 시뮬레이션

```python
import torch
import torch.nn as nn
import time

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(100, 50)
        self.fc2 = nn.Linear(50, 10)
    
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

model = SimpleModel()

# Register backward hook 를 통한 AllReduce 시뮬레이션
allreduce_times = []

def allreduce_hook(name):
    def hook(grad):
        # Simulate AllReduce time (NCCL async)
        allreduce_time = 0.01  # seconds (simplified)
        allreduce_times.append((name, time.time(), allreduce_time))
        # grad 는 수정되지 않음 (실제로는 distributed.all_reduce 호출)
    return hook

# Hook 등록 (forward 의 역순)
for name, param in reversed(list(model.named_parameters())):
    param.register_post_backward_hook(allreduce_hook(name))

# Forward + Backward
X = torch.randn(32, 100)
y = torch.randn(32, 10)

start_backward = time.time()
output = model(X)
loss = nn.MSELoss()(output, y)
loss.backward()
end_backward = time.time()

print(f"Backward time: {(end_backward - start_backward)*1000:.2f} ms")
print(f"AllReduce hooks triggered: {len(allreduce_times)}")
for name, t, dur in allreduce_times:
    print(f"  {name}: AllReduce async triggered")
```

### 실험 3 — Bucket Size Sensitivity (Time Tradeoff)

```python
# Synthetic: measure time with different bucket sizes
# (실제 multi-GPU environment 필요)

import torch
import torch.nn as nn

def measure_backward_time(model, X, y, num_trials=5):
    times = []
    for _ in range(num_trials):
        model.zero_grad()
        start = time.time()
        output = model(X)
        loss = nn.MSELoss()(output, y)
        loss.backward()
        times.append(time.time() - start)
    return sum(times) / len(times)

# Compare different bucket sizes (simulated with different models)
model_large = nn.Sequential(
    *[nn.Linear(1000, 1000) for _ in range(10)]
)
model_small = nn.Sequential(
    *[nn.Linear(100, 100) for _ in range(10)]
)

X = torch.randn(32, 1000)
y = torch.randn(32, 1)

time_large = measure_backward_time(model_large, X, y)
time_small = measure_backward_time(model_small, X, y)

print(f"Large model (big buckets) backward: {time_large*1000:.2f} ms")
print(f"Small model (small buckets) backward: {time_small*1000:.2f} ms")
```

### 실험 4 — Profile 에서 AllReduce Overlap 관찰

```python
import torch
import torch.profiler as profiler

model = nn.Linear(1000, 1000)
X = torch.randn(32, 1000)
y = torch.randn(32, 1)

# Profile
with profiler.profile(
    activities=[profiler.ProfilerActivity.CPU, profiler.ProfilerActivity.CUDA],
    record_shapes=True,
    with_stack=True
) as prof:
    output = model(X)
    loss = nn.MSELoss()(output, y)
    loss.backward()

# Print timeline
print(prof.key_averages().table(sort_by="cuda_time_total", row_limit=10))

# Expected in DDP:
# - backward kernel (compute stream)
# - nccl_all_reduce (communication stream, async)
# - Both should overlap in timeline
```

---

## 🔗 실전 활용

### 1. bucket_cap_mb 튜닝 가이드

```python
# Model size 에 따른 권장값
model_params = sum(p.numel() for p in model.parameters())
model_size_mb = model_params * 4 / 1024 / 1024

if model_size_mb < 100:
    bucket_cap = 5   # Small model: smaller buckets, more overlap chances
elif model_size_mb < 1000:
    bucket_cap = 25  # Medium (default)
else:
    bucket_cap = 100 # Large model: larger buckets to reduce overhead

ddp_model = DDP(model, bucket_cap_mb=bucket_cap)
```

### 2. GPU Profiling 해석

```bash
# NCCL debugging + profiling
NCCL_DEBUG=INFO nvidia-smi dmon -s pucvmet
# Expected: Compute kernel 과 NCCL kernel 이 동시에 running
```

### 3. Bucket 수동 제어 (Advanced)

```python
# PyTorch >= 1.10 에서 gradient_as_bucket_view 옵션
ddp_model = DDP(
    model,
    device_ids=[rank],
    gradient_as_bucket_view=True  # Memory efficiency + faster reduction
)
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| NCCL stream 비차단 | Slow layer 면 CUDA synchronization 발생 |
| AllReduce latency < backward latency | AllReduce-heavy 모델 (many small layers) 은 overlap 곤란 |
| Uniform gradient size | Skewed bucket → uneven workload (Ch7 MoE 에서 심화) |
| bucket_cap_mb 최적값 고정 | Model architecture 마다 다름, 튜닝 필요 |

---

## 📌 핵심 정리

$$\boxed{T_\text{overlap} = T_\text{backward} + \min(T_\text{allreduce}, T_\text{backward\_overlap})}$$

| 요소 | 역할 | 최적화 |
|------|------|--------|
| **Layer-Reverse Bucket** | Earliest-ready AllReduce trigger | Forward 역순 구성 |
| **Async AllReduce** | Compute 와 overlap | NCCL stream 분리 |
| **bucket_cap_mb** | Bucket 크기 조절 | Model size 에 맞게 tuning |
| **NCCL Stream** | GPU 메모리 AllReduce | Compute stream 과 async |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

왜 bucket 을 forward 순서가 아닌 **backward (역순)** 로 구성하는가?

<details><summary>해설</summary>

**답**: Backward pass 는 역순으로 진행되므로, layer-reverse 구성이 **가장 먼저 준비된 bucket 을 가장 먼저 AllReduce** 가능케 함. Forward 순서로 구성하면 마지막 layer 의 gradient 를 AllReduce 하려면 모든 layer 가 backward 될 때까지 대기해야 함.

</details>

### 문제 2 (심화)

bucket_cap_mb 를 매우 작게 (1 MB) 설정하면 어떻게 되는가?

<details><summary>해설</summary>

**답**: 
- Bucket 수 증가 → AllReduce finalize overhead (synchronization, GPU kernel launch) 많아짐
- 각 AllReduce 는 매우 빨지만 (작은 데이터), 총 수행 시간은 오히려 증가할 수 있음
- Rule of thumb: bucket_cap_mb ≥ 10 MB (NCCL 효율성 고려)

</details>

### 문제 3 (논문 비평)

PyTorch DDP 의 gradient bucketing 이 Megatron-LM 의 **pipeline parallelism (PP)** 의 bubble elimination 과 본질적으로 같은가?

<details><summary>해설</summary>

**답**: 비슷하지만 **다름**:
- **DDP bucketing**: Synchronous, AllReduce 만. Communication 은 backward 완료 후에만 시작 가능
- **PP 1F1B**: Forward 와 backward 를 교대로 → pipeline bubble 완전 제거

두 기법 모두 **computation-communication overlap** 을 추구하지만, PP 는 temporal dimension (time-interlace), bucketing 은 spatial dimension (layer grouping) $\square$

</details>

---

<div align="center">

[◀ 이전: 02. PyTorch DDP](./02-pytorch-ddp.md) | [📚 README](../README.md) | [다음: 04. Gradient Accumulation ▶](./04-gradient-accumulation.md)

</div>
