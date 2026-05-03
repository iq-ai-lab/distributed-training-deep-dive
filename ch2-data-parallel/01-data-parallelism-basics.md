# 01. Data Parallelism 의 기본

## 🎯 핵심 질문

- Data Parallelism 에서 모델을 모든 rank 에 복제하고 배치를 분할한 후 gradient 를 AllReduce 해서 평균내는 것이 정확히 어떤 표준 SGD 와 동등한가?
- Synchronous DP 의 gradient averaging 이 mini-batch SGD 의 linearity of gradient 성질에서 어떻게 도출되는가?
- 왜 batch size $B = N \times b$ (per-device batch size $b$, N 개 rank) 일 때 DP 의 업데이트가 batch size $B$ 의 단일 SGD 와 동일한가?
- Per-device 메모리는 $O(\psi)$ 이지만 왜 이것이 model scaling 의 병목이 되는가? (ZeRO 의 동기)
- Asynchronous DP (Hogwild!) 와의 차이는?

---

## 🔍 왜 이 기본이 분산 학습의 출발점인가

Data Parallelism 은 분산 학습의 **가장 직관적이고 구현하기 쉬운** 방식입니다. 그러나 많은 실무자가 "배치를 나누고 gradient 를 평균내면 된다" 라고만 알고, 다음을 정확히 이해하지 못한 채 사용합니다:

1. **Synchronous DP = Larger Mini-Batch SGD** — gradient averaging 의 수학적 등가성 증명
2. **Communication-Computation Trade-off** — AllReduce 의 통신 시간이 전체 벽시계 시간을 좌우
3. **메모리 비효율의 근원** — 모델 전체를 N 개 GPU 에 각각 복사 = $N \times M_\text{model}$
4. **Batch Size Scaling 의 임계값** — critical batch size 이상에서 수렴성 악화 (McCandlish 2018)

이 문서는 DP 의 수학적 기초를 엄밀히 유도하고, 다음 문서들이 다룰 PyTorch 구현, gradient bucketing, gradient accumulation, batch size scaling 의 토대를 다집니다.

---

## 📐 수학적 선행 조건

- **Optimization Theory Deep Dive**: SGD, mini-batch gradient, gradient unbiasedness
- **Linear Algebra**: 벡터/행렬 연산, tensor sum
- **PyTorch Internals**: backward, `torch.optim`, `torch.nn.Module`
- (선택) DeepSpeed / NCCL 기초 — 다음 문서에서 본격 활용

---

## 📖 직관적 이해

### 배치 분할의 직관

표준 mini-batch SGD 에서:
- 배치 크기 $B$ 의 데이터를 모아 gradient $g = \frac{1}{B}\sum_{i=1}^B \nabla_\theta L(\theta; x_i)$ 계산
- 1 step: $\theta \leftarrow \theta - \eta g$

Data Parallelism 에서 (N 개 rank, per-device 배치 $b = B/N$):
- Rank $k$ 는 부분 배치 $x^{(k)}_1, \ldots, x^{(k)}_b$ 에 대해 local gradient $g^{(k)} = \frac{1}{b}\sum_{i=1}^b \nabla L(\theta; x^{(k)}_i)$ 계산
- AllReduce 로 평균: $\bar{g} = \frac{1}{N}\sum_{k=1}^N g^{(k)}$
- 모든 rank 가 동일하게 업데이트: $\theta \leftarrow \theta - \eta \bar{g}$

### 그림: 배치 분할과 AllReduce

```
[Dataset of B samples]
        │
        ├─ B/N samples ──► Rank 0 ──► g^(0) ──┐
        ├─ B/N samples ──► Rank 1 ──► g^(1) ──┤
        └─ B/N samples ──► Rank 2 ──► g^(2) ──┤
                                                  │
                                             AllReduce
                                                  │
                                            g_avg = (g^(0) + g^(1) + g^(2))/3
                                                  │
                                    ┌─────────────┼─────────────┐
                                    ▼             ▼             ▼
                                Rank 0        Rank 1        Rank 2
                            θ ← θ - η g_avg  θ ← θ - η g_avg  θ ← θ - η g_avg
```

### 핵심: Linearity of Gradient

Gradient 는 데이터에 대한 **선형 연산**이므로:

$$g = \frac{1}{B}\sum_{i=1}^B \nabla L(\theta; x_i) = \frac{1}{B} \left(\sum_{j=1}^{N} \sum_{k=1}^{b} \nabla L(\theta; x^{(j)}_k)\right) = \frac{1}{N}\sum_{j=1}^{N} \frac{1}{b}\sum_{k=1}^{b} \nabla L(\theta; x^{(j)}_k) = \frac{1}{N}\sum_{j=1}^{N} g^{(j)}$$

따라서 **AllReduce 후 평균 = 전체 배치의 gradient** $\square$.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Data Parallelism 의 설정

$N$ 개 rank (각 rank 는 하나의 GPU/worker), 모델 파라미터 $\theta \in \mathbb{R}^{\psi}$, loss function $L(\theta; x)$ (scalar).

**공유 모델**: 모든 rank $k = 1, \ldots, N$ 이 동일한 $\theta$ 복사본 보유.

**배치 분할**: 크기 $B$ 의 데이터셋에서 $B = N \times b$ 개 샘플을 균등하게 분할. Rank $k$ 는 local batch $\mathcal{B}_k$ (크기 $b$) 에서만 학습.

### 정의 2.2 — Local Gradient 와 Global Gradient

**Local gradient** (rank $k$ 에서):
$$g^{(k)} := \nabla_\theta \hat{L}^{(k)}(\theta), \quad \hat{L}^{(k)}(\theta) := \frac{1}{b}\sum_{i \in \mathcal{B}_k} L(\theta; x_i)$$

**Global gradient** (synchronous DP):
$$\bar{g} := \frac{1}{N}\sum_{k=1}^{N} g^{(k)}$$

### 정의 2.3 — Synchronous DP vs Standard Mini-Batch SGD

**Synchronous DP 의 업데이트**:
$$\theta_{t+1}^{(k)} = \theta_t^{(k)} - \eta \bar{g}_t, \quad \forall k$$

**Standard Mini-Batch SGD** (batch size $B = N \times b$):
$$\theta_{t+1} = \theta_t - \eta g_B, \quad g_B := \frac{1}{B}\sum_{i=1}^{B} \nabla L(\theta_t; x_i)$$

---

## 🔬 정리와 증명

### 정리 2.1 (DP 의 Equivalence) — Synchronous DP = Mini-Batch SGD

동일한 학습률 $\eta$ 에서, synchronous DP 의 gradient averaging 은 batch size $B = N \times b$ 의 표준 mini-batch SGD 와 **정확히 동일**한 업데이트를 생성한다.

**정리**. Rank $k$ 에서의 업데이트:
$$\theta_{t+1}^{(k)} = \theta_t - \eta \bar{g}_t, \quad \text{where} \quad \bar{g}_t = \frac{1}{N}\sum_{j=1}^{N} \nabla_{\theta_t} \hat{L}^{(j)}(\theta_t)$$

는 다음과 동등하다:
$$\theta_{t+1} = \theta_t - \eta \nabla_{\theta_t} L_B(\theta_t), \quad \text{where} \quad L_B(\theta_t) := \frac{1}{B}\sum_{i=1}^{B} L(\theta_t; x_i)$$

**증명**:

Linearity of gradient 를 사용:
$$\bar{g}_t = \frac{1}{N}\sum_{j=1}^{N} \left(\frac{1}{b}\sum_{i \in \mathcal{B}_j} \nabla L(\theta_t; x_i)\right) = \frac{1}{Nb}\sum_{j=1}^{N}\sum_{i \in \mathcal{B}_j} \nabla L(\theta_t; x_i)$$

$\cup_{j=1}^{N} \mathcal{B}_j = \{1, \ldots, B\}$ (disjoint union) 이므로:
$$\bar{g}_t = \frac{1}{B}\sum_{i=1}^{B} \nabla L(\theta_t; x_i) = \nabla_{\theta_t} L_B(\theta_t) \qquad \square$$

### 정리 2.2 (Gradient Unbiasedness)

모든 rank 에서 계산한 local gradient $g^{(k)}$ 들의 평균이 unbiased estimator 임을 보장한다.

**정리**. 배치 크기 $b$ 에서:
$$\mathbb{E}_{x \sim \text{batch}_k}[g^{(k)}] = \nabla_\theta \mathbb{E}_{x \sim \text{data}}[L(\theta; x)]$$

따라서 AllReduce 후 평균도 unbiased:
$$\mathbb{E}\left[\frac{1}{N}\sum_{j=1}^{N} g^{(j)}\right] = \mathbb{E}[g^{(1)}] = \nabla_\theta \mathbb{E}[L(\theta; x)]$$

**증명**: 각 rank 의 배치가 independent 하고 전체 데이터셋에서 uniform sampling 되므로, local gradient 의 기대값이 true gradient 와 일치. $\square$

### 정리 2.3 (메모리 사용) — Per-Rank vs Full Model

Synchronous DP 에서 per-rank 메모리:
- Model parameters: $\psi$ bytes (FP32 기준)
- Gradients (계산 중): $\psi$ bytes
- Optimizer states (Adam): $2\psi$ bytes ($m, v$)
- **Total per-rank**: $\approx 4\psi$ bytes (사실 더, FP16 mixed precision 등)

비교:
- **Single-GPU**: $4\psi$ bytes
- **N-GPU DP**: $4\psi$ bytes per GPU = $4N\psi$ bytes total $\Rightarrow$ **ZeRO stage 1 의 동기** (gradient sharding 으로 per-rank $2\psi$ 로 감축)

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Gradient Averaging 의 동등성

```python
import torch
import torch.nn as nn
import numpy as np

# 간단한 모델
torch.manual_seed(42)
model = nn.Linear(10, 1)
theta_init = model.weight.data.clone()

# 배치 생성: B=8, N=2 rank 로 분할
B = 8
N = 2
b = B // N
torch.manual_seed(42)
X = torch.randn(B, 10)
y = torch.randn(B, 1)

# 방법 1: 전체 배치로 한 번에 gradient 계산
model1 = nn.Linear(10, 1)
model1.weight.data = theta_init.clone()
loss_fn = nn.MSELoss()
y_pred = model1(X)
loss = loss_fn(y_pred, y)
grad_full = torch.autograd.grad(loss, model1.weight, create_graph=False)[0]

# 방법 2: Rank 별로 분할해서 gradient 계산 후 평균
grads = []
for rank in range(N):
    X_local = X[rank*b:(rank+1)*b]
    y_local = y[rank*b:(rank+1)*b]
    
    model_local = nn.Linear(10, 1)
    model_local.weight.data = theta_init.clone()
    
    y_pred_local = model_local(X_local)
    loss_local = loss_fn(y_pred_local, y_local)
    grad_local = torch.autograd.grad(loss_local, model_local.weight)[0]
    grads.append(grad_local)

grad_avg = torch.stack(grads).mean(dim=0)

# 비교
print("Method 1 (Full Batch) gradient norm: {:.6f}".format(grad_full.norm().item()))
print("Method 2 (DP AllReduce) gradient norm: {:.6f}".format(grad_avg.norm().item()))
print("Difference (should be ~0): {:.2e}".format((grad_full - grad_avg).abs().max().item()))
```

### 실험 2 — N rank 에서의 Synchronous Update

```python
import torch
import torch.nn as nn

# 간단한 2-layer MLP
class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc1 = nn.Linear(10, 5)
        self.fc2 = nn.Linear(5, 1)
    
    def forward(self, x):
        return self.fc2(torch.relu(self.fc1(x)))

# 초기화
torch.manual_seed(42)
model = SimpleModel()
initial_params = {name: p.data.clone() for name, p in model.named_parameters()}

# 데이터 생성
B = 16
N = 4
b = B // N
X = torch.randn(B, 10)
y = torch.randn(B, 1)

loss_fn = nn.MSELoss()
lr = 0.01

# 방법 1: 단일 GPU 에서 전체 배치
model1 = SimpleModel()
for name, p in model1.named_parameters():
    p.data = initial_params[name].clone()
y_pred1 = model1(X)
loss1 = loss_fn(y_pred1, y)
loss1.backward()

# 방법 2: N rank 에서 분할 후 평균
gradients = {name: [] for name, _ in model.named_parameters()}

for rank in range(N):
    X_local = X[rank*b:(rank+1)*b]
    y_local = y[rank*b:(rank+1)*b]
    
    model_local = SimpleModel()
    for name, p in model_local.named_parameters():
        p.data = initial_params[name].clone()
    
    y_pred_local = model_local(X_local)
    loss_local = loss_fn(y_pred_local, y_local)
    loss_local.backward()
    
    for name, p in model_local.named_parameters():
        if p.grad is not None:
            gradients[name].append(p.grad.clone())

# AllReduce 평균
for name in gradients:
    gradients[name] = torch.stack(gradients[name]).mean(dim=0)

print("Full Batch gradients (from single GPU):")
for name, p in model1.named_parameters():
    if p.grad is not None:
        print("  {}: {:.6f}".format(name, p.grad.norm().item()))

print("\nDP Averaged gradients:")
for name, grad in gradients.items():
    print("  {}: {:.6f}".format(name, grad.norm().item()))

print("\nMax difference per param:")
for name, p in model1.named_parameters():
    if p.grad is not None:
        diff = (p.grad - gradients[name]).abs().max().item()
        print("  {}: {:.2e}".format(name, diff))
```

### 실험 3 — Batch Size 영향

```python
# Loss surface 관찰 (간단한 2D convex 함수)
import matplotlib.pyplot as plt

def quadratic_loss(x, y, scale=1.0):
    return scale * (x**2 + 4*y**2)

batch_sizes = [1, 4, 16]
colors = ['red', 'green', 'blue']
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

for idx, B in enumerate(batch_sizes):
    ax = axes[idx]
    x, y = 2.0, 2.0
    trajectory = [(x, y)]
    lr = 0.1
    
    for _ in range(100):
        noise_scale = 1.0 / np.sqrt(B)
        gx = 2*x + np.random.randn() * noise_scale
        gy = 8*y + np.random.randn() * noise_scale
        
        x -= lr * gx
        y -= lr * gy
        trajectory.append((x, y))
    
    trajectory = np.array(trajectory)
    ax.plot(trajectory[:, 0], trajectory[:, 1], 'o-', color=colors[idx], markersize=3)
    ax.scatter([0], [0], color='black', s=100, marker='*', label='Optimum')
    ax.set_title('Batch Size B={}'.format(B))
    ax.set_xlabel('x')
    ax.set_ylabel('y')
    ax.grid(True, alpha=0.3)

plt.tight_layout()
print("Batch size scaling visualization generated")
```

### 실험 4 — Unbiasedness 검증

```python
from sklearn.datasets import make_regression

X_data, y_data = make_regression(n_samples=1000, n_features=5, random_state=42)
X_data = torch.FloatTensor(X_data)
y_data = torch.FloatTensor(y_data).unsqueeze(1)

model = nn.Linear(5, 1)
loss_fn = nn.MSELoss()

# True gradient
y_pred_full = model(X_data)
loss_full = loss_fn(y_pred_full, y_data)
loss_full.backward()
true_grad = model.weight.grad.clone()

# Batch gradient (100 trials)
N_trials = 100
batch_size = 32
batch_grads = []

for _ in range(N_trials):
    model.weight.grad.zero_()
    indices = torch.randperm(len(X_data))[:batch_size]
    X_batch = X_data[indices]
    y_batch = y_data[indices]
    
    y_pred = model(X_batch)
    loss = loss_fn(y_pred, y_batch)
    loss.backward()
    batch_grads.append(model.weight.grad.clone())

batch_grad_mean = torch.stack(batch_grads).mean(dim=0)

print("True Gradient (Full Data): {:.6f}".format(true_grad.norm().item()))
print("Batch Gradient Mean (100 trials): {:.6f}".format(batch_grad_mean.norm().item()))
print("Mean error (E[g_batch] - g_true): {:.2e}".format((batch_grad_mean - true_grad).norm().item()))
```

---

## 🔗 실전 활용

### 1. PyTorch DistributedDataParallel (DDP) 의 의미

이 정리는 PyTorch 의 `DistributedDataParallel` 을 왜 이렇게 설계했는지 설명합니다:
- 모든 rank 가 동일한 모델을 복사 (정의 2.1)
- Backward 후 자동으로 gradient AllReduce (정리 2.1)
- 모든 rank 가 동일 lr 로 업데이트 (동기화)

### 2. Communication vs Computation Trade-off

배치 크기 $B = N \times b$ 가 증가하면:
- **Gradient variance ↓** (better convergence 이론)
- **Communication 상대 시간 ↑** (allreduce 는 step 당 1 회, 여러 step 으로 분산)
- **Batch size scaling rule** (Ch2-05) 로 학습률 조정 필요

### 3. 메모리 계산

Per-rank 메모리:
$$M_\text{rank} = \psi + \psi + 2\psi + O(\psi) \approx 4\psi$$

전체: $M_\text{total} = N \times M_\text{rank}$ — **ZeRO 로 감축 가능**.

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Synchronous 업데이트 | Stragglers 있으면 대기 |
| 배치 크기가 동일 | Unbalanced 배치는 이론 위반 |
| Gradient averaging 의 linearity | Non-additive regularization 복잡 |
| AllReduce 정확성 | 부동점 오차 무시 가능 |
| Model 이 GPU 메모리에 맞음 | 초대형 모델은 TP/PP 필요 |

---

## 📌 핵심 정리

$$\boxed{\bar{g}_t = \frac{1}{N}\sum_{j=1}^{N} g^{(j)} = \nabla_\theta L_B(\theta_t)}$$

| 개념 | 정의 | 의미 |
|------|------|------|
| **Synchronous DP** | 모든 rank 에서 배치 $b$ 학습 후 gradient AllReduce | N rank 합치면 batch size $B = Nb$ SGD |
| **Linearity of Gradient** | $\nabla(\sum c_i f_i) = \sum c_i \nabla f_i$ | Averaging 이 정확함 |
| **Unbiasedness** | $\mathbb{E}[g^{(k)}] = \nabla L$ | 편향 없는 추정 |
| **AllReduce** | $\bar{g} = (g^{(1)} + \cdots + g^{(N)})/N$ | Collective communication |
| **Per-Rank Memory** | $\approx 4\psi$ | Scaling bottleneck |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Synchronous DP 에서 N=4 rank 가 있고 각 rank 에서 배치 크기 $b=32$ 로 학습한다. 이것이 정확히 어떤 표준 SGD 의 업데이트와 동등한가?

<details><summary>해설</summary>

**답**: Batch size $B = 4 \times 32 = 128$ 인 mini-batch SGD 와 동등.

**설명**: 정리 2.1 에 의해, 각 rank 의 gradient 평균이 batch size 128 의 gradient 와 정확히 같음. $\square$

</details>

### 문제 2 (심화)

Linearity of gradient 를 명시적으로 사용하여 AllReduce 후 평균이 전체 배치의 gradient 와 같은지 보이라.

<details><summary>해설</summary>

**답**: 미분과 합의 선형성으로부터 직접 도출.

$$\bar{g} = \frac{1}{N}\sum_{k=1}^{N} \frac{1}{b}\sum_{i \in \mathcal{B}_k} \nabla L = \frac{1}{Nb}\sum_{i=1}^{B} \nabla L = \nabla L_B$$

(배치들이 disjoint partition) $\square$

</details>

### 문제 3 (논문 비평)

Goyal et al. (2017) 는 linear scaling rule (batch 8배 ↔ learning rate 8배) 를 주장했다. 왜 계속 배치를 크게 하면 결국 수렴이 나빠지는가?

<details><summary>해설</summary>

**답**: Critical batch size $B_c$ 를 초과하면 gradient noise scale 로 인해 learning rate 를 더 이상 키울 수 없음 (McCandlish 2018).

**대응**: Warmup schedule + square root scaling ($\eta \propto \sqrt{B}$). $\square$

</details>

---

<div align="center">

[◀ 이전: Ch1-05. Bandwidth vs Latency](../ch1-collective/05-bandwidth-vs-latency.md) | [📚 README](../README.md) | [다음: 02. PyTorch DDP ▶](./02-pytorch-ddp.md)

</div>
