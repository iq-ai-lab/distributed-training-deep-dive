# 04. Gradient Accumulation

## 🎯 핵심 질문

- Gradient accumulation (GA) 이 정확히 무엇인가? (effective batch size 증가 vs model update 빈도 변화)
- `model.no_sync()` context manager 가 어떻게 AllReduce 를 selective 하게 skip 하는가?
- Gradient accumulation 시 effective batch size $B_\text{eff} = B_\text{local} \times N \times K$ (K: accumulation steps) 이 정확히 어떻게 계산되는가?
- Batch Normalization / Layer Normalization 이 GA 와 어떤 interaction 을 가지는가?
- GA 없이 큰 배치를 쓰는 것과 GA 로 효과적 큰 배치를 구성하는 것의 차이는?

---

## 🔍 왜 이 기법이 메모리-배치 크기 trade-off 에서 핵심인가

많은 실무 문제에서 **단일 배치를 GPU 메모리에 담기 어렵지만, 더 큰 배치 크기로 학습하고 싶습니다**. Gradient accumulation 은 이를 해결하는 표준 기법입니다:

1. **개념**: K 개의 micro-batch 에서 gradient 를 누적하고, K 스텝 후에 optimizer step 실행
2. **수학**: K 개 gradient 를 더하면 $K$ 배 큰 배치의 gradient 와 동등
3. **비용**: K 배 더 많은 forward/backward 계산 (약 K 배 시간)
4. **메모리**: Per-GPU batch size 는 변하지 않음 (추가 메모리 없음)

그러나 **Batch Normalization 과의 상호작용** 은 복잡합니다. BN 은 각 micro-batch 의 통계를 사용하므로, effective batch size 와 BN 의 batch size 가 다릅니다 (ch2-04 에서 자세히).

---

## 📐 수학적 선행 조건

- **Ch2-01, 02, 03**: Data Parallelism, DDP, Bucket overlapping
- **Optimization Theory**: Gradient accumulation 과 SGD 동등성
- **PyTorch Autograd**: `zero_grad()`, `backward()`, graph accumulation
- (선택) Batch Normalization 통계 (running mean/var)

---

## 📖 직관적 이해

### 시나리오: 메모리 제약

```
Available GPU memory: 8 GB

Scenario A: Single Large Batch
┌─────────────────────────────┐
│ Model params: 2 GB          │
│ Activations (B=256): 4 GB   │
│ Gradients: 2 GB             │
│ Optimizer states (Adam): 2 GB
│ Total: 10 GB > 8 GB ❌ OOM
└─────────────────────────────┘

Scenario B: Gradient Accumulation (K=4 steps)
Step 1:  Micro-batch (B=64) forward + backward, grad accumulate
         Memory: 2 + 1 + 2 = 5 GB ✓
Step 2:  Next micro-batch, grad += ...
Step 3:  ...
Step 4:  grad_final → optimizer.step() (effective B=256)
         Same memory footprint, but effective batch 256
```

### Gradient Accumulation 의 수학

K 개 micro-batch $\mathcal{B}_1, \ldots, \mathcal{B}_K$ (각 크기 $b$):

**Without accumulation** (한 번에 $B = Kb$ 배치):
$$g_\text{full} = \frac{1}{Kb}\sum_{i=1}^{Kb} \nabla L(\theta; x_i)$$

**With accumulation** (K 번 누적):
$$g_\text{accum} = \sum_{k=1}^{K} \frac{1}{b}\sum_{i \in \mathcal{B}_k} \nabla L(\theta; x_i) = \frac{1}{b}\sum_{i=1}^{Kb} \nabla L(\theta; x_i)$$

따라서 $g_\text{full} = \frac{1}{K} g_\text{accum}$ (평균 내야 함).

---

## ✏️ 엄밀한 정의

### 정의 2.10 — Gradient Accumulation

**Micro-batch size** $b$ (single forward/backward), **accumulation steps** $K$, **local world size** $N$ (DDP ranks) 에서:

$$B_\text{eff} = b \times K \times N$$

**Update rule**:
- Step $1, \ldots, K-1$: 
  $$\tilde{g}_k = \nabla_\theta L(\theta; \mathcal{B}_k), \quad G := G + \tilde{g}_k$$
  (with `model.no_sync()` to skip AllReduce)
  
- Step $K$ (accumulation complete):
  $$\bar{G} = G + \tilde{g}_K \quad \text{(AllReduce enabled)}$$
  $$\theta \leftarrow \theta - \eta \cdot \frac{\bar{G}}{B_\text{eff}}$$

### 정의 2.11 — no_sync() Context Manager

```python
with model.no_sync():
    output = model(X_micro)
    loss = criterion(output, y_micro)
    loss.backward()  # gradient accumulated, NO AllReduce
```

Result: backward 후에도 AllReduce 가 trigger 되지 않음 → gradient 는 local rank 내에서만 누적.

### 정의 2.12 — Batch Normalization 과 GA 의 상호작용

**GA 없이** (batch size $B$):
- BN 의 batch statistics: mean/var 는 $B$ 샘플 기반
- Training: `running_mean`, `running_var` 는 이 batch statistics 를 exponential averaging

**GA 있이** (micro-batch size $b$, K steps):
- BN 의 batch statistics: 각 step 에서 $b$ 샘플 기반 (작은 배치)
- Training: `running_mean`, `running_var` 는 $b$-sized statistics 로 K 번 update
- **문제**: Running statistics 가 effective batch 의 statistics 를 정확히 반영하지 않음

**권장 대응**:
- BN 을 LayerNorm 으로 교체 (statistics-free)
- 또는 synchronized BN (cross-rank batch 통계 사용)

---

## 🔬 정리와 증명

### 정리 2.10 (GA 의 Gradient 동등성)

K 개의 micro-batch $\mathcal{B}_1, \ldots, \mathcal{B}_K$ (각 크기 $b$) 에 대해, K 번의 gradient accumulation 후 (AllReduce + normalize) 의 gradient 는 **single batch $B = Kb$ 의 standard mini-batch SGD 와 동등**하다.

**정리**.
$$\frac{1}{Kb}\sum_{k=1}^{K}\sum_{i \in \mathcal{B}_k} \nabla L(\theta; x_i) = \frac{1}{K}\sum_{k=1}^{K} g_k \quad \text{(normalize by } Kb \text{)}$$

**증명**:

각 step $k$ 에서:
$$g_k = \frac{1}{b}\sum_{i \in \mathcal{B}_k} \nabla L(\theta; x_i)$$

Accumulation:
$$G = \sum_{k=1}^{K} g_k = \sum_{k=1}^{K} \frac{1}{b}\sum_{i \in \mathcal{B}_k} \nabla L(\theta; x_i) = \frac{1}{b}\sum_{i=1}^{Kb} \nabla L(\theta; x_i)$$

Normalize by $K$ (DDP 에서 N rank 있으면 추가로 $N$ 으로 나눔):
$$\frac{G}{K} = \frac{1}{Kb}\sum_{i=1}^{Kb} \nabla L(\theta; x_i) \qquad \square$$

### 정리 2.11 (no_sync() 의 AllReduce Skip)

**정리**. `with model.no_sync()` 블록 내에서의 backward 는 AllReduce hook 을 disable 하고, gradient 는 local rank 내에서만 누적된다.

**증명 sketch**: PyTorch DDP 는 backward 중 gradient bucket 이 complete 되면 AllReduce 를 async 로 launch 한다 (Ch2-03). `no_sync()` 는 이 hook 을 temporarily unregister 하므로, backward 후에도 AllReduce 가 실행되지 않는다. $\square$

### 정리 2.12 (BN Statistics 의 GA 문제)

**정리**. Batch Normalization 과 gradient accumulation 을 함께 쓸 때, BN 의 running statistics 는 micro-batch (크기 $b$) 기반으로 업데이트 되지만, 모델의 gradient 는 effective batch (크기 $Kb$) 기반이다. 따라서 BN statistics ≠ training data statistics → inference 에서 mismatch 발생.

**Quantitative bound** (Chen et al. 2016):
$$\|\text{BN\_running\_mean} - \mathbb{E}_\text{data}[\cdot]\| \propto \frac{1}{\sqrt{b}}$$

Micro-batch $b$ 가 작을수록 (K 클수록) bias 커짐 → validation accuracy 저하.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Gradient Accumulation 동등성

```python
import torch
import torch.nn as nn

torch.manual_seed(42)

# 모델
model = nn.Linear(10, 1)
criterion = nn.MSELoss()

# 데이터: 총 100 samples
X_full = torch.randn(100, 10)
y_full = torch.randn(100, 1)

# 방법 1: Single batch (batch_size=100)
model1 = nn.Linear(10, 1)
model1.weight.data = model.weight.data.clone()
model1.bias.data = model.bias.data.clone()

output1 = model1(X_full)
loss1 = criterion(output1, y_full)
grad_single = torch.autograd.grad(loss1, model1.weight)[0]

# 방법 2: Gradient accumulation (K=5, micro_batch=20)
model2 = nn.Linear(10, 1)
model2.weight.data = model.weight.data.clone()
model2.bias.data = model.bias.data.clone()

K = 5
micro_batch = 20
grad_accum = torch.zeros_like(model2.weight.grad or model2.weight)

for k in range(K):
    X_micro = X_full[k*micro_batch:(k+1)*micro_batch]
    y_micro = y_full[k*micro_batch:(k+1)*micro_batch]
    
    output_k = model2(X_micro)
    loss_k = criterion(output_k, y_micro)
    
    # Normalize each loss by number of samples in micro-batch
    loss_k_normalized = loss_k / K
    if k == 0:
        grad_k = torch.autograd.grad(loss_k_normalized, model2.weight)[0]
        grad_accum = grad_k
    else:
        grad_k = torch.autograd.grad(loss_k_normalized, model2.weight)[0]
        grad_accum += grad_k

print("Single batch gradient:\n", grad_single)
print("\nGradient accumulation gradient:\n", grad_accum)
print("\nDifference:", (grad_single - grad_accum).norm().item())
```

### 실험 2 — no_sync() 효과 시뮬레이션

```python
import torch
import torch.nn as nn

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 5)
        self.fc2 = nn.Linear(5, 1)
    
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

model = SimpleModel()

# Simulate AllReduce with counter
allreduce_count = [0]

class MockDDP(nn.Module):
    def __init__(self, module):
        super().__init__()
        self.module = module
        self.no_sync_mode = False
        
        # Register backward hooks
        for param in self.module.parameters():
            param.register_post_backward_hook(self._allreduce_hook)
    
    def _allreduce_hook(self, grad):
        if not self.no_sync_mode:
            allreduce_count[0] += 1
    
    def forward(self, x):
        return self.module(x)
    
    def no_sync(self):
        # Context manager
        class NoSyncContext:
            def __init__(self, ddp):
                self.ddp = ddp
            def __enter__(self):
                self.ddp.no_sync_mode = True
            def __exit__(self, *args):
                self.ddp.no_sync_mode = False
        return NoSyncContext(self)

# Test
model = MockDDP(model)
criterion = nn.MSELoss()
K = 3

allreduce_count[0] = 0

for k in range(K):
    X = torch.randn(32, 10)
    y = torch.randn(32, 1)
    
    if k < K - 1:
        with model.no_sync():
            output = model(X)
            loss = criterion(output, y)
            loss.backward()
    else:
        output = model(X)
        loss = criterion(output, y)
        loss.backward()

print(f"AllReduce count: {allreduce_count[0]}")
print(f"Expected: {2} (only last backward)")
```

### 실험 3 — Batch Normalization 과 GA 의 상호작용

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# 모델 with BN
class ModelWithBN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 10)
        self.bn1 = nn.BatchNorm1d(10)
        self.fc2 = nn.Linear(10, 1)
    
    def forward(self, x):
        x = self.bn1(torch.relu(self.fc1(x)))
        return self.fc2(x)

# Data
X_train = torch.randn(1000, 10)
y_train = torch.randn(1000, 1)
dataset = TensorDataset(X_train, y_train)

# Scenario A: Large batch (size=100)
model_A = ModelWithBN()
loader_A = DataLoader(dataset, batch_size=100, shuffle=True)
criterion = nn.MSELoss()
optimizer_A = torch.optim.SGD(model_A.parameters(), lr=0.01)

model_A.train()
for epoch in range(1):
    for X_batch, y_batch in loader_A:
        output = model_A(X_batch)
        loss = criterion(output, y_batch)
        optimizer_A.zero_grad()
        loss.backward()
        optimizer_A.step()

print("Model A (Large batch) BN running mean (first 5):")
print(model_A.bn1.running_mean[:5])

# Scenario B: Gradient accumulation (micro-batch=20, K=5)
model_B = ModelWithBN()
loader_B = DataLoader(dataset, batch_size=20, shuffle=True)
optimizer_B = torch.optim.SGD(model_B.parameters(), lr=0.01)

model_B.train()
K = 5
step_count = 0
for epoch in range(1):
    for X_batch, y_batch in loader_B:
        output = model_B(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        step_count += 1
        
        if step_count % K == 0:
            optimizer_B.step()
            optimizer_B.zero_grad()

print("\nModel B (Gradient Accumulation, micro=20) BN running mean (first 5):")
print(model_B.bn1.running_mean[:5])

print("\nDifference in BN running mean:")
print((model_A.bn1.running_mean - model_B.bn1.running_mean)[:5])
```

### 실험 4 — Effective Batch Size vs True Batch Statistics

```python
import numpy as np

# Simulate: true data distribution
true_mean = 5.0
true_std = 2.0

# Scenario 1: Single batch of 100
np.random.seed(42)
batch_100 = np.random.normal(true_mean, true_std, 100)
bn_mean_100 = batch_100.mean()
bn_std_100 = batch_100.std()

# Scenario 2: 5 micro-batches of 20
np.random.seed(42)
bn_means_20 = []
for k in range(5):
    batch_20 = np.random.normal(true_mean, true_std, 20)
    bn_means_20.append(batch_20.mean())

bn_mean_20_avg = np.mean(bn_means_20)
bn_mean_20_running = np.cumsum(bn_means_20) / np.arange(1, 6)

print(f"True mean: {true_mean:.4f}")
print(f"Batch-100 mean: {bn_mean_100:.4f}")
print(f"Micro-batch-20 mean (average): {bn_mean_20_avg:.4f}")
print(f"Micro-batch-20 running mean (final): {bn_mean_20_running[-1]:.4f}")
print(f"\nError (batch-100 vs true): {abs(bn_mean_100 - true_mean):.4f}")
print(f"Error (micro-20 avg vs true): {abs(bn_mean_20_avg - true_mean):.4f}")
```

---

## 🔗 실전 활용

### 1. Gradient Accumulation Loop 구현

```python
accumulation_steps = 4
micro_batch_size = 32

for epoch in range(num_epochs):
    for i, (X, y) in enumerate(train_loader):
        output = model(X)
        loss = criterion(output, y)
        
        # Scale loss to micro-batch
        loss_scaled = loss / accumulation_steps
        
        if i % accumulation_steps == accumulation_steps - 1:
            # Last accumulation: enable AllReduce
            loss_scaled.backward()
            optimizer.step()
            optimizer.zero_grad()
        else:
            # Not last: skip AllReduce
            with model.no_sync():
                loss_scaled.backward()
```

### 2. Effective Batch Size 계산

```python
micro_batch_size = 32
world_size = 4  # 4 GPUs (DDP)
accumulation_steps = 8

effective_batch_size = micro_batch_size * world_size * accumulation_steps
print(f"Effective batch: {effective_batch_size}")  # 32 * 4 * 8 = 1024
```

### 3. BN 문제 해결 방법

```python
# 방법 1: LayerNorm 으로 교체 (권장)
model = nn.Sequential(
    nn.Linear(100, 100),
    nn.LayerNorm(100),  # BN 대신 LN
    nn.Linear(100, 10)
)

# 방법 2: SyncBatchNorm (cross-rank statistics)
from torch.nn.modules.batchnorm import SyncBatchNorm
model = model.convert_syncbn_model(model)  # requires distributed environment
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Loss 가 additive | Custom loss (예: contrastive) 는 accumulation 복잡 |
| Optimizer 가 gradient 누적 허용 | Momentum-based optimizers (Adam, SGD+momentum) 는 accumulation 미지원 옵션 |
| BN statistics 무시 가능 | Large gap (micro 5% vs effective 20% batch) 시 LayerNorm 권장 |
| Gradient scale 정규화 | `loss.backward()` 전에 `loss / accumulation_steps` 필수 |

---

## 📌 핵심 정리

$$\boxed{B_\text{eff} = b \times K \times N, \quad g_\text{eff} = \frac{1}{B_\text{eff}}\sum_{i=1}^{B_\text{eff}} \nabla L}$$

| 요소 | 정의 | 실전 |
|------|------|------|
| **Micro-batch** | $b$ samples per forward | Memory constraint |
| **Accumulation steps** | $K$ backward before optimizer.step() | Time ↑ by K |
| **Effective batch** | $B_\text{eff} = bKN$ | Convergence property |
| **no_sync()** | Skip AllReduce in intermediate steps | Reduce communication K-1 times |
| **BN mismatch** | Running stats ≠ effective batch stats | Use LayerNorm or SyncBN |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

$b=32$, $K=4$, $N=2$ (DDP ranks) 일 때 effective batch size 는?

<details><summary>해설</summary>

**답**: $B_\text{eff} = 32 \times 4 \times 2 = 256$

</details>

### 문제 2 (심화)

GA 를 사용할 때 learning rate 를 조정해야 하는가?

<details><summary>해설</summary>

**답**: **아니오**. Gradient accumulation 은 배치 크기를 증가시키는 것과 수학적으로 동등하므로, 배치 크기 scaling 규칙 (Ch2-05) 을 따라야 하지만, accumulation step 자체로는 추가 조정 불필요.

(단, $b$를 작게 줄였으므로 실제 배치 크기 대비 학습률 재계산 필요)

</details>

### 문제 3 (논문 비평)

왜 큰 배치를 한 번에 처리하지 않고 gradient accumulation 을 사용하는가? (메모리는 같은데?)

<details><summary>해설</summary>

**답**: 
1. **Activation memory**: 큰 배치는 activation 을 모두 메모리에 보관해야 하지만, GA 는 micro-batch 크기만큼만 필요
2. **Gradient checkpointing 과 호환**: Small micro-batch + gradient checkpointing 조합으로 메모리 극적 절감 (Ch6)
3. **Distributed data loading**: 각 rank 가 다른 배치를 async 로 로드 가능 (overlap 기회)

→ Practical 관점에서 GA 는 필수 기법.

</details>

---

<div align="center">

[◀ 이전: 03. Gradient Bucket 과 Overlap](./03-gradient-bucket-overlap.md) | [📚 README](../README.md) | [다음: 05. Batch Size Scaling Rules ▶](./05-batch-size-scaling.md)

</div>
