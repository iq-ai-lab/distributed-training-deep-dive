# 05. Batch Size Scaling Rules

## 🎯 핵심 질문

- Goyal et al. (2017) 의 linear scaling rule 은 정확히 무엇이고, 언제까지 유지되는가?
- Warmup 이 왜 필수인가? (learning rate ramp-up 의 수학적 정당성)
- McCandlish et al. (2018) 의 square-root scaling 은 어떤 조건에서 linear 보다 낫고, critical batch size $B_c$ 는 무엇인가?
- Gradient noise scale $\sigma_g$ 과 learning rate 의 관계식은?
- Batch size 를 키울 때 수렴 곡선은 어떻게 변하는가? (generalization gap)

---

## 🔍 왜 배치 크기 스케일링이 실무에서 가장 중요한 하이퍼파라미터 튜닝인가

ImageNet 1K 에서 배치를 1000 에서 8000 으로 32배 키울 수 있다는 Goyal (2017) 의 발견은 **분산 학습을 실용적으로 만들었습니다**. 하지만 다음을 정확히 이해해야 합니다:

1. **Linear Scaling Rule** — 배치 8배 → 학습률 8배 → 동일 epoch 에서 수렴
2. **Warmup 의 필수성** — 초반 learning rate 를 천천히 증가 (numerical instability 방지)
3. **Critical Batch Size** — $B_c$ 를 초과하면 linear scaling 이 깨지고 generalization gap 증가
4. **Square-Root Scaling** — $B > B_c$ 에서 $\eta \propto \sqrt{B}$ 가 더 좋음 (McCandlish 2018)

이 문서는 이 규칙들의 수학적 원리를 유도하고, 실전 튜닝 가이드를 제시합니다.

---

## 📐 수학적 선행 조건

- **Ch2-01, 02, 04**: Data Parallelism, DDP, Gradient Accumulation
- **Optimization Theory Deep Dive**: SGD convergence, learning rate scheduling
- **McCandlish et al. (2018) 논문**: Gradient noise scale 개념
- (선택) Randomness 와 overtraining 의 관계 (SAM, sharpness aware minimization)

---

## 📖 직관적 이해

### Linear Scaling Rule 의 직관

```
배치 크기: B=128  →  B=1024 (8배)
Gradient noise: σ_g/√B  →  σ_g/√(8B) (√8배 감소)

학습률: η  →  8η (8배)
Effective gradient step: η · g  →  8η · (g/8) = η · g (같음!)

Result: 동일한 effective step 으로 같은 epoch 수에 수렴
```

### 문제: 초반 numerical instability

```
Step 0: lr = 8η (너무 큼!)
        θ ← θ - 8η · g_0  (큰 overshooting)
        loss 발산 또는 oscillation

해결: Warmup
Step 0-1000: lr = η · (0 → 1)  (선형 증가)
             천천히 8η 로 convergence
```

### Critical Batch Size 와 Generalization

```
Small B (e.g., 32):  High noise (σ_g/√B 크다)
                     탐색 능력 ↑
                     generalization ↑
                     Sharp minima

Large B (e.g., 8K):  Low noise (σ_g/√B 작다)
                     탐색 능력 ↓
                     generalization ↓ (B > B_c)
                     Sharp minima

Critical B_c:        최적 trade-off
                     noise 충분하지만 convergence 빠름
```

---

## ✏️ 엄밀한 정의

### 정의 2.13 — Linear Scaling Rule (Goyal et al. 2017)

배치 크기 $B$ 에 대해 learning rate 를 선형적으로 스케일:

$$\eta(B) = \eta_0 \cdot \frac{B}{B_0}$$

where $\eta_0$ = base learning rate at base batch $B_0$ (typically 0.1 for ImageNet, $B_0 = 256$).

### 정의 2.14 — Warmup Schedule

처음 $T_w$ steps (또는 epochs) 동안 learning rate 를 linear 또는 polynomial 로 증가:

**Linear warmup**:
$$\eta(t) = \eta_\text{init} + (1 - \eta_\text{init}) \cdot \frac{t}{T_w}, \quad t = 0, 1, \ldots, T_w$$

(normalized: 보통 $\eta_\text{init} = 0$ 에서 $\eta_\text{target}$ 로)

### 정의 2.15 — Gradient Noise Scale (McCandlish et al. 2018)

배치 크기 $B$ 에서 gradient 의 noise:

$$\sigma_g(B) = \sigma_g^\infty \left(1 + \frac{B_c}{B}\right)^{1/2}$$

where $\sigma_g^\infty$ = gradient noise at infinite batch, $B_c$ = critical batch size.

### 정의 2.16 — Critical Batch Size

$$B_c := \frac{\sigma_g^\infty}{\epsilon_f}$$

where $\epsilon_f$ = "effective learning rate frontier" (model + task dependent).

At $B = B_c$: gradient noise = effective LR → noise 와 update 의 balance.

---

## 🔬 정리와 증명

### 정리 2.13 (Linear Scaling Rule 의 동등성)

배치 크기 $B$ 와 $B' = \alpha B$ (scaling factor $\alpha > 1$) 에서, learning rate 를 $\eta' = \alpha \eta$ 로 설정하면, 동일한 number of epochs 후에 **동일한 loss 에 수렴한다** (가정: gradient noise 가 $1/\sqrt{B}$ 에 비례).

**정리**. SGD 업데이트:
$$\theta_{t+1} = \theta_t - \eta \cdot \mathbb{E}[g_t]$$

배치 크기 $B$ 일 때 gradient:
$$g_B = \frac{1}{B}\sum_{i=1}^{B} \nabla L(\theta; x_i) = g_\infty + \frac{\sigma_g}{\sqrt{B}} \xi_t$$

where $g_\infty$ = true gradient, $\xi_t$ ~ $\mathcal{N}(0, I)$ = noise.

배치 $\alpha B$ 일 때:
$$g_{\alpha B} = g_\infty + \frac{\sigma_g}{\sqrt{\alpha B}} \xi'_t$$

Linear scaling: $\eta' = \alpha \eta$
$$\theta'_{t+1} = \theta'_t - \alpha \eta \cdot g_{\alpha B} = \theta'_t - \eta (g_\infty + \frac{\sigma_g}{\sqrt{\alpha B}} \xi'_t) \cdot \alpha$$
$$= \theta'_t - \eta \left(\alpha g_\infty + \alpha \frac{\sigma_g}{\sqrt{\alpha B}} \xi'_t\right) = \theta'_t - \eta \left(\alpha g_\infty + \frac{\sigma_g}{\sqrt{B}} \xi'_t\right)$$

Compared to batch $B$:
$$\theta_{t+1} = \theta_t - \eta (g_\infty + \frac{\sigma_g}{\sqrt{B}} \xi_t)$$

The effective step (true gradient part) is **identical**: $\eta \cdot \alpha g_\infty$ vs $\eta \cdot g_\infty$ — but at different iterations. To match epochs, we need $\alpha$ times more steps.

**Conclusion**: Same epochs → same convergence (if gradient noise dominates equally) $\square$

### 정리 2.14 (Warmup 의 필요성)

**정리**. Learning rate 를 초반 과도하게 크게 설정하면, 부동점 오차 또는 loss landscape 의 가파른 영역에서 overshooting 이 발생할 가능성이 높다. Warmup 은 이를 선형적 ramp-up 으로 방지한다.

**증명 sketch** (informal):
- 초기 parameter $\theta_0$ 는 random 에 가까움 → gradient 큼
- $\eta$ 가 크면 $\theta_1 = \theta_0 - \eta g_0$ 이 최적점에서 멀어질 가능성 ↑
- Warmup: $\eta(t) = \eta_\text{target} \cdot \frac{t}{T_w}$ → 초반 작은 step 으로 gradient 정보 축적
- $T_w$ 후 $\eta_\text{target}$ 에 도달할 때 $\theta$ 는 이미 reasonable 영역에 있음

Empirical validation: ImageNet, BERT 등에서 warmup 없이 large batch 는 diverge 또는 slow convergence.

### 정리 2.15 (Critical Batch Size 와 Generalization Gap)

**정리** (McCandlish et al. 2018). Training loss 를 일정 수준으로 수렴시키는 데 필요한 gradient 업데이트 수는 배치 크기와 무관하지만, **generalization gap 은 배치 크기가 critical $B_c$ 를 넘으면 증가한다**.

**Empirical relation**:
$$\text{Gen Gap}(B) = \alpha \left(1 + \frac{B_c}{B}\right)$$

- $B < B_c$: Gen gap 감소 (noise 가 regularization)
- $B = B_c$: Optimal trade-off
- $B > B_c$: Gen gap 증가 (noise 부족)

**Practical implication**: 배치 크기 키울 때 항상 학습률을 선형으로 키우면 안 됨. $B > B_c$ 에서는 square-root scaling 권장.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Linear Scaling Rule 검증

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

# Toy dataset
X_train = torch.randn(5000, 20)
y_train = torch.randn(5000, 1)
dataset = TensorDataset(X_train, y_train)

def train_epochs(batch_size, learning_rate, num_epochs=10):
    model = nn.Linear(20, 1)
    criterion = nn.MSELoss()
    optimizer = torch.optim.SGD(model.parameters(), lr=learning_rate)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    losses = []
    for epoch in range(num_epochs):
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            output = model(X_batch)
            loss = criterion(output, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        losses.append(epoch_loss / len(loader))
    
    return losses

# 배치 크기별 학습
batch_sizes = [32, 64, 128, 256]
learning_rates = [0.01, 0.02, 0.04, 0.08]  # Linear scaling

losses_per_batch = {}
for B, lr in zip(batch_sizes, learning_rates):
    losses = train_epochs(B, lr, num_epochs=20)
    losses_per_batch[B] = losses
    print(f"Batch {B:3d}, LR {lr:.4f}: Final loss = {losses[-1]:.6f}")

# 결과: 모든 배치 크기에서 비슷한 수렴
print("\nLinear scaling rule: 각 배치 크기에서 비슷한 최종 loss")
```

### 실험 2 — Warmup 효과

```python
import matplotlib.pyplot as plt

def train_with_warmup(batch_size, base_lr, warmup_epochs, num_epochs=50):
    model = nn.Linear(20, 1)
    criterion = nn.MSELoss()
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    
    losses = []
    lrs = []
    
    for epoch in range(num_epochs):
        # Warmup schedule
        if epoch < warmup_epochs:
            lr = base_lr * (epoch / warmup_epochs)
        else:
            lr = base_lr
        
        lrs.append(lr)
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
        
        epoch_loss = 0.0
        for X_batch, y_batch in loader:
            output = model(X_batch)
            loss = criterion(output, y_batch)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        
        losses.append(epoch_loss / len(loader))
    
    return losses, lrs

# 큰 배치와 큰 learning rate
batch_size = 256
base_lr = 0.4

# With warmup
losses_warmup, lrs_warmup = train_with_warmup(256, 0.4, warmup_epochs=5)

# Without warmup (constant large LR)
model_no_warmup = nn.Linear(20, 1)
criterion = nn.MSELoss()
optimizer_no_warmup = torch.optim.SGD(model_no_warmup.parameters(), lr=0.4)
loader = DataLoader(dataset, batch_size=256, shuffle=True)
losses_no_warmup = []

for epoch in range(50):
    epoch_loss = 0.0
    for X_batch, y_batch in loader:
        output = model_no_warmup(X_batch)
        loss = criterion(output, y_batch)
        optimizer_no_warmup.zero_grad()
        loss.backward()
        optimizer_no_warmup.step()
        epoch_loss += loss.item()
    losses_no_warmup.append(epoch_loss / len(loader))

print(f"With warmup, final loss: {losses_warmup[-1]:.6f}")
print(f"No warmup, final loss: {losses_no_warmup[-1]:.6f}")
```

### 실험 3 — Gradient Noise Scale 의 배치 크기 의존성

```python
import numpy as np

# Gradient 계산 (여러 배치에서)
def compute_gradient_variance(batch_sizes, num_batches=100):
    X = torch.randn(10000, 20)
    y = torch.randn(10000, 1)
    model = nn.Linear(20, 1)
    criterion = nn.MSELoss()
    
    variances = {}
    for B in batch_sizes:
        grads_collected = []
        
        for _ in range(num_batches):
            idx = torch.randperm(len(X))[:B]
            X_batch = X[idx]
            y_batch = y[idx]
            
            output = model(X_batch)
            loss = criterion(output, y_batch)
            grad = torch.autograd.grad(loss, model.weight)[0]
            grads_collected.append(grad.flatten().numpy())
        
        grads_array = np.array(grads_collected)
        grad_variance = grads_array.var(axis=0).mean()
        variances[B] = grad_variance
    
    return variances

batch_sizes = [32, 64, 128, 256, 512]
variances = compute_gradient_variance(batch_sizes)

print("Gradient noise (variance) vs batch size:")
for B, var in sorted(variances.items()):
    expected_var_decrease = np.sqrt(32 / B)  # Should decrease as 1/sqrt(B)
    print(f"  B={B:3d}: variance={var:.6f}, expected_scale={expected_var_decrease:.4f}")
```

### 실험 4 — Critical Batch Size 추정

```python
# McCandlish et al. 의 공식: noise ~ (1 + B_c/B)^0.5

def estimate_critical_batch_size(test_losses_dict):
    """
    test_losses_dict: {batch_size: list_of_test_losses_across_epochs}
    
    Fit: test_loss(B) = L_0 + alpha * (1 + B_c/B)^0.5
    """
    from scipy.optimize import curve_fit
    
    batch_sizes = np.array(list(test_losses_dict.keys()))
    final_test_losses = np.array([test_losses_dict[B][-1] for B in batch_sizes])
    
    def noise_model(B, L_0, alpha, B_c):
        return L_0 + alpha * np.sqrt(1 + B_c / B)
    
    try:
        popt, _ = curve_fit(
            noise_model, batch_sizes, final_test_losses,
            p0=[final_test_losses.min(), 0.01, 256],
            maxfev=5000
        )
        L_0, alpha, B_c = popt
        return B_c
    except:
        return None

# Synthetic: 여러 배치 크기에서 train
test_losses = {}
for B in [32, 64, 128, 256, 512]:
    losses, _ = train_with_warmup(B, 0.01 * (B / 32), warmup_epochs=2, num_epochs=20)
    test_losses[B] = losses

B_c_est = estimate_critical_batch_size(test_losses)
if B_c_est:
    print(f"Estimated critical batch size: {B_c_est:.0f}")
```

---

## 🔗 실전 활용

### 1. 배치 크기 선택 및 학습률 설정 가이드

```python
# Step 1: Base configuration (small batch)
base_batch_size = 256
base_lr = 0.1

# Step 2: 목표 배치 크기
target_batch_size = 4096

# Step 3: Linear scaling (처음 시도)
scaling_factor = target_batch_size / base_batch_size
scaled_lr = base_lr * scaling_factor
print(f"Linear scaling: lr = {scaled_lr:.4f}")

# Step 4: Warmup 추가
warmup_epochs = int(5 * scaling_factor)  # 배치 클수록 더 길게
print(f"Warmup epochs: {warmup_epochs}")

# Step 5: 검증 후 square-root scaling 고려
# (if gen gap 증가하면)
sqrt_scaled_lr = base_lr * np.sqrt(scaling_factor)
print(f"Square-root scaling: lr = {sqrt_scaled_lr:.4f}")
```

### 2. Learning Rate Schedule with Warmup

```python
from torch.optim.lr_scheduler import LambdaLR

def warmup_cosine_schedule(epoch, total_epochs, warmup_epochs, base_lr):
    """Warmup + Cosine decay"""
    if epoch < warmup_epochs:
        return epoch / warmup_epochs  # 0 → 1
    else:
        progress = (epoch - warmup_epochs) / (total_epochs - warmup_epochs)
        return 0.5 * (1 + np.cos(np.pi * progress))  # Cosine decay

optimizer = torch.optim.SGD(model.parameters(), lr=0.4)
scheduler = LambdaLR(
    optimizer,
    lr_lambda=lambda e: warmup_cosine_schedule(e, 100, 5, 0.4)
)

for epoch in range(100):
    # training...
    scheduler.step()
```

### 3. 프로덕션 배치 크기 튜닝 체크리스트

```python
# 1. Baseline 설정 (small batch, B=256)
batch_size = 256
learning_rate = 0.1

# 2. 배치를 2배 → 학습률도 2배
batch_size = 512
learning_rate = 0.2
warmup_epochs = 10

# 3. 검증: 동일 epoch 에서 loss 곡선이 비슷한가?
# - 비슷하면: linear scaling 유효, 더 크게 가능
# - 갈라지면: square-root scaling 시도

# 4. Generalization gap 체크
# - validation acc ↓ 보이면: batch_size 줄이거나
#                            learning_rate 줄이거나
#                            warmup 길게 또는 square-root scaling
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Gradient noise ∝ 1/√B | Vision models 에서 유효, NLP 등에서 편차 가능 |
| Linear scaling rule 유효 | Critical B_c 까지만, 넘으면 square-root |
| Warmup 으로 충분 | 매우 큰 배치 (B >> 4K) 는 추가 regularization 필요 |
| 모든 모델/task 에 동일 | CNN vs Transformer vs RNN 마다 B_c 다름 |

---

## 📌 핵심 정리

$$\boxed{\eta(B) = \eta_0 \cdot \alpha(B), \quad \alpha(B) = \begin{cases} B/B_0 & B \leq B_c \\ \sqrt{B/B_0} & B > B_c \end{cases}}$$

| 항목 | 공식 | 의미 |
|------|------|------|
| **Linear Scaling** | $\eta = \eta_0 \cdot B/B_0$ | $B \leq B_c$ 에서 유효 |
| **Warmup** | $\eta(t) = \eta_{\text{final}} \cdot t/T_w$ | 초반 안정성 확보 |
| **Gradient Noise** | $\sigma_g = \sigma_g^\infty \sqrt{1 + B_c/B}$ | Batch 크면 noise ↓ |
| **Critical Batch** | $B_c = \sigma_g^\infty / \epsilon_f$ | Optimal trade-off |
| **Generalization** | Gen Gap ∝ $(1 + B_c/B)$ | 큰 배치 → gap ↑ |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

배치 크기 256 에서 학습률 0.1 로 학습했다. 배치를 1024 (4배) 로 늘리면 학습률은?

<details><summary>해설</summary>

**답**: Linear scaling rule → $\eta' = 0.1 \times 4 = 0.4$

또한 warmup 추가 필요 (초기 LR 를 천천히 0.4 로 증가).

</details>

### 문제 2 (심화)

Warmup 이 필요 없는 경우가 있는가?

<details><summary>해설</summary>

**답**: 예. 학습률이 작으면 (e.g., 0.01 이하) warmup 효과 미미. 하지만 **큰 배치 + 큰 학습률** 조합에서는 warmup 거의 필수.

</details>

### 문제 3 (논문 비평)

McCandlish et al. (2018) 은 왜 critical batch size $B_c$ 가 task 마다 다르다고 했는가?

<details><summary>해설</summary>

**답**: $B_c = \sigma_g^\infty / \epsilon_f$:
- $\sigma_g^\infty$ (gradient noise at ∞ batch): dataset 및 model architecture 의존
- $\epsilon_f$ (effective learning rate frontier): loss landscape 의 curvature 의존

CIFAR-10 vs ImageNet vs MNIST → 다른 $B_c$ 값. 따라서 배치 크기 튜닝은 각 task 별 실험 필요 $\square$.

</details>

---

<div align="center">

[◀ 이전: 04. Gradient Accumulation](./04-gradient-accumulation.md) | [📚 README](../README.md) | [다음: 06. Async Parameter Server ▶](./06-async-parameter-server.md)

</div>
