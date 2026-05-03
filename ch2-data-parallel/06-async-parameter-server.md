# 06. Async Parameter Server

## 🎯 핵심 질문

- Hogwild! (Recht et al. 2011) 에서 lock-free SGD 가 정확히 무엇인가? (atomic update 와 stale gradient)
- Parameter server (Li et al. 2014, Facebook 등) 의 push-pull 패턴은 어떻게 동작하고, synchronous 대비 얼마나 빠른가?
- Staleness bound 는 무엇이고, convergence 에 어떤 영향을 미치는가?
- Asynchronous SGD 가 수렴하지 않는 경우는?
- 언제 async 를 쓰고 언제 synchronous DP 를 쓸까? (trade-off 분석)

---

## 🔍 왜 Async 가 과거의 기술인가? (그리고 간헐적으로 다시 떠오르는 이유)

Synchronous DP (Ch2-01~05) 는 모든 rank 가 동기화되므로 **stragglers 의 영향이 크습니다**. 반면 asynchronous SGD 는 각 worker 가 독립적으로 parameter server 에 gradient push → parameter pull → update 하므로 latency variance 에 robust 합니다.

그러나:

1. **Stale gradient** — 다른 worker 들의 update 를 반영하지 않은 오래된 gradient 사용 → convergence slow-down
2. **Numerical instability** — 여러 worker 의 update 가 동시에 parameter 를 수정 → race condition, NaN 위험
3. **Debugging 어려움** — nondeterministic execution

**최근 재조명**: 
- Federated learning (device 들이 자주 offline)
- Gradient compression (sparse + async 조합)
- Edge computing (heterogeneous devices)

이 문서는 async SGD 의 이론과 실무적 한계를 다룹니다.

---

## 📐 수학적 선행 조건

- **Ch2-01, 02**: Data Parallelism, Synchronous gradient averaging
- **Optimization Theory Deep Dive**: SGD convergence (convex/non-convex)
- **Recht et al. (2011, Hogwild!)**: Lock-free SGD 원논문
- **Li et al. (2014, Parameter Servers)**: Distributed optimization 전략
- (선택) Variance reduction (SVRG, SAGA)

---

## 📖 직관적 이해

### Synchronous vs Asynchronous

```
SYNCHRONOUS (DDP)
  Step 1:     All workers compute gradient (wait for slowest)
              ↓
  Step 2:     AllReduce (wait all to complete)
              ↓
  Step 3:     Optimizer step (all in sync)

  Cost: max(compute_time, allreduce_time) per step


ASYNCHRONOUS (Hogwild! / Parameter Server)
  Worker 0:  compute g_0 → update param → compute g_0' → ...
  Worker 1:                compute g_1 → update param → compute g_1' → ...
  Worker 2:                             compute g_2 → update param → ...
              (workers 는 서로 기다리지 않음)

  Cost: average(compute_time), 최대한 안 기다림
        But: stale gradient 누적
```

### Hogwild! 의 원리

```
Shared parameter vector θ (메모리에 한 번만)

Worker 0: read θ → compute g_0(θ_old) → θ ← θ - η g_0
                                          ↑ atomic update (CPU 캐시 사용, 메모리 직접 접근)

Worker 1: read θ → compute g_1(θ_old) → θ ← θ - η g_1
             (θ 는 이미 worker 0 에서 update 되었지만, worker 1 은 old θ 로 compute)

결과: "Stale" gradient 사용, 하지만 atomic update 덕분에 race condition 없음
```

### Parameter Server 패턴

```
┌─────────────────────────────────────┐
│  Parameter Server (중앙 θ 보유)      │
└─────────────────────────────────────┘
        ↑ push gradient              ↓ pull parameter
        │                            │
    ┌─────┐ ┌─────┐ ┌─────┐    ┌─────┐ ┌─────┐ ┌─────┐
    │W₀   │ │W₁   │ │W₂   │    │W₀   │ │W₁   │ │W₂   │
    │-----|→|-----|→|-----|→   │←----|←|←----|←|←----|
    │comp │ │comp │ │comp │    │upd  │ │upd  │ │upd  │
    └─────┘ └─────┘ └─────┘    └─────┘ └─────┘ └─────┘

Asynchrony: Workers 는 different parameters 에 작동 가능
           Server 의 θ update rate 는 workers 의 平均 속도에만 의존
```

---

## ✏️ 엄밀한 정의

### 정의 2.17 — Asynchronous SGD (Hogwild!)

각 worker $k$ 가 parameter $\theta$ (공유 메모리) 에 대해:

$$\theta \leftarrow \theta - \eta_k \nabla L(\theta_k^{t_k}; x_k)$$

where $\theta_k^{t_k}$ = worker $k$ 가 읽은 parameter (시간 $t_k$), 현재 시간과 다를 수 있음 (staleness $\tau_k = t_\text{now} - t_k$).

**Atomic update**: CPU/GPU 의 atomic operation 으로 동시성 보장 (race condition 없음).

### 정의 2.18 — Staleness

Worker $k$ 의 staleness $\tau_k(t)$:

$$\tau_k(t) = t - t_k, \quad t_k = \text{last read time of worker } k$$

Average staleness: $\bar{\tau} = \frac{1}{K}\sum_k \tau_k$.

### 정의 2.19 — Parameter Server (Synchronous-ish)

각 iteration $t$:
1. **Pull**: Worker $k$ 는 current $\theta(t)$ request
2. **Compute**: $g_k(t) = \nabla L(\theta(t); \mathcal{B}_k)$
3. **Push**: Send $g_k(t)$ to parameter server
4. **Server update**: $\theta(t+1) = \theta(t) - \eta \frac{1}{K}\sum_k g_k(t)$

**Synchronous** variant: server 가 모든 worker 의 push 를 기다림 (slow).
**Asynchronous** variant: server 가 push 를 받으면 즉시 update (fast, but stale).

---

## 🔬 정리와 증명

### 정리 2.16 (Hogwild! 의 Convergence - Convex)

**정리** (Recht et al. 2011). Loss function $L$ 이 convex 이고, gradient 가 bounded 일 때, Hogwild! SGD 는 staleness $\tau_k$ 에 대한 조건하에서 수렴한다:

$$\mathbb{E}[\|g_k(t)\|^2] \leq G^2 \quad \text{(bounded gradient)}$$
$$\tau_\text{max} \leq \text{poly}(d, G)$$

여기서 $d$ = dimension, 그러면:

$$\lim_{T \to \infty} \frac{1}{T}\sum_{t=0}^{T-1} \mathbb{E}[\|\nabla L(\theta(t))\|^2] = O\left(\frac{1}{\sqrt{T}} + \frac{\tau_\text{max}}{d}\right)$$

$\tau_\text{max}$ 가 $d$ 에 비해 작으면 asynchronous 도 convergence 보장.

**Proof sketch**: 
- Staleness 는 "noise" 로 취급
- Bounded staleness ≈ bounded variance → standard SGD 수렴 증명과 유사
- Key condition: $\tau_\text{max} < d$ (parameter 수보다 staleness 작아야 함)

### 정리 2.17 (Parameter Server 의 Synchronization-Free Speedup)

**정리**. Synchronous parameter server (모든 worker wait) 와 asynchronous (no wait) 를 비교:

**Synchronous cost per step**:
$$T_\text{sync} = \max_k t_k + t_\text{server\_update}$$

**Asynchronous cost per step**:
$$T_\text{async} = \text{average}_k t_k + t_\text{server\_update}$$

Speedup (stragglers 있을 때):
$$\text{Speedup} = \frac{\max_k t_k}{\text{avg}_k t_k}$$

Example: 10 workers, 9 개는 1초, 1 개는 10초:
- Sync: 10 + overhead = ~11 sec/step
- Async: 1.9 + overhead = ~2.9 sec/step
- **Speedup: ~3.8배**

하지만 staleness 로 인해 convergence 느려질 수 있음 (trade-off).

### 정리 2.18 (Non-Convex Convergence 의 어려움)

**정리** (최근 연구, Zheng et al. 2017 등). Non-convex loss (neural networks) 에서 asynchronous SGD:

$$\mathbb{E}[\|\nabla L(\theta(T))\|^2] = O\left(\frac{1}{\sqrt{T}} + \frac{\tau_\text{max}^2}{T}\right)$$

$\tau_\text{max}^2$ term 이 새로 등장 → staleness 의 quadratic impact (convex 는 linear).

**Implication**: 큰 delay 는 non-convex 에서 더욱 문제. → Federated learning 등에서 gradient compression + async 조합 필요.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Hogwild! 의 Race Condition 없음 검증

```python
import torch
import threading
import numpy as np

# Shared parameter
theta = torch.tensor([0.0], requires_grad=False)

def hogwild_worker(worker_id, iterations=100, eta=0.01):
    """Shared memory 에 직접 업데이트"""
    global theta
    
    for t in range(iterations):
        # Read (potentially stale)
        theta_read = theta.clone()
        
        # Compute gradient (synthetic)
        g = theta_read * 2 + np.random.randn() * 0.1
        
        # Update (atomic in practice, simulated)
        theta = theta - eta * g
        
        if worker_id == 0 and t % 20 == 0:
            print(f"Worker 0, iter {t}: theta={theta.item():.6f}")

# Multi-threaded Hogwild!
threads = []
for w in range(3):
    t = threading.Thread(target=hogwild_worker, args=(w, 100, 0.01))
    threads.append(t)
    t.start()

for t in threads:
    t.join()

print(f"\nFinal theta (Hogwild!): {theta.item():.6f}")

# 비교: Sequential (no async)
theta_seq = torch.tensor([0.0], requires_grad=False)
for t in range(300):  # 3 workers × 100 iter
    theta_read = theta_seq.clone()
    g = theta_read * 2 + np.random.randn() * 0.1
    theta_seq = theta_seq - 0.01 * g

print(f"Final theta (Sequential): {theta_seq.item():.6f}")
print(f"Both should be similar magnitude (different due to randomness)")
```

### 실험 2 — Staleness 의 영향

```python
import numpy as np

# Convex quadratic: L(θ) = ||θ||^2
# Gradient: ∇L(θ) = 2θ
# Optimal: θ* = 0

def simulate_async_sgd(num_workers, iterations, staleness_max, eta=0.01):
    """Parameter server 시뮬레이션"""
    theta = np.array([1.0])  # 초기값
    history = [theta.copy()]
    
    last_read_time = np.zeros(num_workers)  # 각 worker 가 last read 한 시간
    
    for t in range(iterations):
        # 각 worker 가 parameter read + compute + push
        theta_at_t = theta.copy()
        
        # Simulate staleness: 일부 worker 는 old parameter 사용
        staleness_values = np.random.randint(0, staleness_max + 1, num_workers)
        
        # Gradient (with stale parameter)
        grads = []
        for w in range(num_workers):
            # Worker w 는 t - staleness_values[w] 시점의 θ 사용
            theta_stale = history[max(0, t - staleness_values[w])][0]
            g = 2 * theta_stale  # ∇L = 2θ
            grads.append(g)
        
        # Average gradient
        avg_grad = np.mean(grads)
        
        # Server update
        theta = theta - eta * avg_grad
        history.append(theta.copy())
    
    return np.array(history)

# 실험
staleness_max_values = [0, 2, 5, 10]
colors = ['blue', 'green', 'orange', 'red']

for staleness, color in zip(staleness_max_values, colors):
    history = simulate_async_sgd(
        num_workers=4,
        iterations=100,
        staleness_max=staleness,
        eta=0.01
    )
    print(f"Max staleness {staleness:2d}: θ(final)={history[-1,0]:.6f}, iterations to converge={len(history)}")

# 결과: staleness ↑ → convergence slow
```

### 실험 3 — Parameter Server 의 Push-Pull 패턴

```python
import time
import numpy as np
from collections import defaultdict

class ParameterServer:
    def __init__(self, theta_dim):
        self.theta = np.zeros(theta_dim)
        self.gradient_buffer = defaultdict(lambda: None)
        self.push_count = 0
        self.pull_count = 0
    
    def pull(self, worker_id):
        """Worker 가 current parameter 요청"""
        self.pull_count += 1
        return self.theta.copy()
    
    def push(self, worker_id, gradient):
        """Worker 가 gradient 전송"""
        self.gradient_buffer[worker_id] = gradient
        self.push_count += 1
        
        # Asynchronous: 모든 worker 를 기다리지 않고 즉시 업데이트
        if len(self.gradient_buffer) > 0:
            avg_grad = np.mean(list(self.gradient_buffer.values()))
            self.theta -= 0.01 * avg_grad
            self.gradient_buffer.clear()
    
    def get_theta(self):
        return self.theta.copy()

# Simulation
server = ParameterServer(theta_dim=10)

def worker_loop(server, worker_id, iterations):
    """Worker process"""
    for t in range(iterations):
        # Pull
        theta = server.pull(worker_id)
        
        # Compute gradient
        grad = np.random.randn(10) + theta.sum() / 10
        
        # Push
        server.push(worker_id, grad)
        
        time.sleep(np.random.uniform(0.001, 0.01))  # Variable compute time

# Multi-threaded
threads = []
for w in range(3):
    import threading
    t = threading.Thread(target=worker_loop, args=(server, w, 20))
    threads.append(t)
    t.start()

for t in threads:
    t.join()

print(f"Parameter Server final θ (mean): {server.get_theta().mean():.6f}")
print(f"Total pulls: {server.pull_count}, pushes: {server.push_count}")
```

### 실험 4 — Convergence Comparison: Sync vs Async

```python
def train_sync(X, y, iterations, eta=0.01):
    """Synchronous SGD"""
    theta = np.zeros(X.shape[1])
    losses = []
    
    for t in range(iterations):
        # All workers compute gradient
        grad = X.T @ (X @ theta - y) / len(X)
        
        # Synchronize
        theta = theta - eta * grad
        loss = np.mean((X @ theta - y)**2)
        losses.append(loss)
    
    return theta, losses

def train_async(X, y, iterations, eta=0.01, num_workers=4, staleness_max=2):
    """Asynchronous SGD (simulated)"""
    theta = np.zeros(X.shape[1])
    losses = []
    history = [theta.copy()]
    
    n_samples = len(X)
    batch_size = n_samples // num_workers
    
    for t in range(iterations):
        # Simulate workers with staleness
        grads = []
        for w in range(num_workers):
            # Stale read
            staleness = np.random.randint(0, staleness_max + 1)
            theta_read = history[max(0, t - staleness)]
            
            # Local batch
            idx = np.random.choice(n_samples, batch_size)
            grad = X[idx].T @ (X[idx] @ theta_read - y[idx]) / batch_size
            grads.append(grad)
        
        # Average
        theta = theta - eta * np.mean(grads, axis=0)
        history.append(theta.copy())
        loss = np.mean((X @ theta - y)**2)
        losses.append(loss)
    
    return theta, losses

# 데이터
np.random.seed(42)
X = np.random.randn(1000, 50)
y = np.random.randn(1000)

# 비교
_, losses_sync = train_sync(X, y, 100)
_, losses_async = train_async(X, y, 100, staleness_max=3)

print("Convergence comparison (first 10 iterations):")
for i in range(10):
    print(f"  Iter {i:2d}: Sync={losses_sync[i]:.6f}, Async={losses_async[i]:.6f}")

print(f"\nSync final loss: {losses_sync[-1]:.6f}")
print(f"Async final loss: {losses_async[-1]:.6f}")
```

---

## 🔗 실전 활용

### 1. 언제 Async 를 쓸까?

```python
# Async 가 유리한 경우:
# - Stragglers 많음 (heterogeneous 배치 처리 시간)
# - Edge computing (노드가 자주 offline)
# - Federated learning (통신 비용 > compute)

# Sync 가 유리한 경우:
# - 모든 노드가 균등한 성능
# - 큰 배치 크기 (staleness bound 만족)
# - 정확한 수렴 필요 (generalization critical)
```

### 2. 실무: Gradient Compression + Async

```python
# Async 안정화 기법: Sparse gradient + variance reduction
def sparse_push(gradient, sparsity=0.9):
    """Top-k gradient 만 전송"""
    k = max(1, int(gradient.size * (1 - sparsity)))
    top_k_idx = np.argsort(np.abs(gradient.flatten()))[-k:]
    sparse_grad = np.zeros_like(gradient)
    sparse_grad.flat[top_k_idx] = gradient.flat[top_k_idx]
    return sparse_grad

# Parameter server 에서:
# 받은 sparse gradients 를 accumulate
# -> variance reduction + staleness robustness
```

### 3. 모니터링

```python
# Async system metrics
print("Average staleness: {:.2f} iterations".format(avg_staleness))
print("Gradient freshness: {:.1f}%".format(100 * (1 - avg_staleness / max_delay)))
print("Throughput (samples/sec): {:.0f}".format(total_samples / elapsed_time))
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Bounded staleness $\tau_\text{max}$ | Unbounded delay → divergence 위험, timeout/deadline 필요 |
| Atomic update 가능 | GPU 에서 atomic add 는 느림, 대신 gradient buffer accumulate |
| Convex 또는 weakly non-convex | Highly non-convex (deep NN) → large staleness 는 문제 |
| Deterministic 불필요 | Debugging/testing 어려움 (nondeterministic) |

---

## 📌 핵심 정리

$$\boxed{\theta(t) \leftarrow \theta(t) - \eta \nabla L(\theta(t - \tau); \mathcal{B}_t), \quad \tau = \text{staleness}}$$

| 패턴 | 특성 | 장점 | 단점 |
|------|------|------|------|
| **Hogwild!** | Lock-free SGD, CPU shared memory | Simple, fast | Stale grad, CPU 只 |
| **Parameter Server** | Central parameter, worker push-pull | Distributed, scalable | Async 복잡성 |
| **Sync DDP** | All-reduce per step | Convergence 정확 | Stragglers 영향 |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Hogwild! 에서 "atomic update" 가 필수 이유는?

<details><summary>해설</summary>

**답**: Atomic 없으면 worker A 와 B 가 동시에 θ 를 수정할 때, 한 worker 의 update 가 다른 worker 의 update 를 덮어쓸 수 있음 (race condition) → 부정확한 parameter.

Atomic: CPU 의 single instruction 으로 read-modify-write 를 원자적으로 실행 → 두 worker 의 update 모두 반영됨.

</details>

### 문제 2 (심화)

Staleness $\tau_\text{max} = 100$ (동시 100 개 worker) 일 때, convergence 보장되는가?

<details><summary>해설</summary>

**답**: Recht et al. 의 정리 조건: $\tau_\text{max} < \text{poly}(d)$ (dimension 의 다항식).

100 workers 면 staleness 도 크지만, parameter dimension $d$ 가 충분히 크면 (e.g., $d > 10^6$ in deep NN) 여전히 수렴 가능.

단, 실제로는 gradient noise 증가로 느려짐 → 학습률 감소 필요.

</details>

### 문제 3 (논문 비평)

최근 federated learning (FL) 에서 왜 async 가 다시 주목받는가?

<details><summary>해설</summary>

**답**: FL 의 특성:
- 디바이스가 intermittently available (mobile, IoT)
- 동기화 강제 불가능
- 통신 비용 >> compute 비용

Async + gradient compression 조합:
- Device offline 무시 (no blocking)
- Sparse gradient 전송 (bandwidth ↓)
- Variance reduction (staleness robustness)

→ Practical FL 에서 Async 거의 필수. Sync 대안은 "stragglers 를 기다림" = 시간 낭비.

</details>

---

<div align="center">

[◀ 이전: 05. Batch Size Scaling Rules](./05-batch-size-scaling.md) | [📚 README](../README.md) | [다음: Ch3-01. Model Parallelism 의 동기 ▶](../ch3-tensor-parallel/01-model-parallelism-motivation.md)

</div>
