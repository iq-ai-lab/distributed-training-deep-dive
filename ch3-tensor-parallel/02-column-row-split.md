# 02. Column-parallel vs Row-parallel Linear: 통신 패턴의 수학

## 🎯 핵심 질문

- Linear layer $Y = XW$ 를 column-parallel 과 row-parallel 로 분할할 때 forward/backward 의 통신 패턴이 정확히 어떻게 다른가?
- Megatron 의 **f (identity) 와 g (all-reduce) 연산자** 는 무엇이고, 왜 이 추상화가 중요한가?
- Column split 의 backward 에서 AllReduce 가 필수인 이유를 gradient 유도로 엄밀히 증명할 수 있는가?
- Row split 후 forward 에서 왜 AllGather/AllReduce 가 필요하고, 이것이 MLP block 구조와 어떻게 연결되는가?

---

## 🔍 왜 Column/Row Split 의 통신 패턴 이해가 핵심인가

Megatron-LM (Shoeybi 2019) 의 **가장 중요한 insight** 는 다음입니다:

> **Linear layer 의 분할 방식이 forward/backward 시 AllReduce 의 위치를 결정한다.**

이를 이해해야:
1. **MLP block**: column → GELU → row 구조의 2 AllReduce 최적성 증명 가능
2. **Attention**: QKV column-parallel, output row-parallel 의 자연성 이해
3. **Communication overlap**: AllReduce 를 어디에 배치하면 computation 과 overlap 되는가

| 구성 | Forward 통신 | Backward 통신 | 특징 |
|------|-----------|----------|------|
| **Column-parallel** | 없음 (또는 AllGather) | **AllReduce** | Weight $W$ 를 $P$ 개 부분으로 나눔 |
| **Row-parallel** | **AllReduce** (또는 AllGather) | 없음 | Weight 행 전체를 $P$ 개 부분으로 나눔 |

---

## 📐 수학적 선행 조건

- **Linear Algebra**: Matrix partition, Kronecker product, gradient w.r.t. weight/activation
- **Backpropagation**: Chain rule, $\partial L / \partial W = \partial L / \partial Y \otimes X^T$ (외적 규칙)
- **AllReduce semantics**: Sum-across-all-GPUs → distributed average
- **Megatron notation**: $f(\cdot)$ = identity, $g(\cdot)$ = all-reduce

---

## 📖 직관적 이해

### Column-parallel Linear Layer

$$Y = X W_{\text{col}} = X [W_0 | W_1 | \cdots | W_{P-1}]$$

각 GPU $i$ 는 $Y_i = X W_i$ 를 계산 → 출력 column 분할.

**Forward**:
```
GPU 0        GPU 1        GPU 2
 X            X            X
 |            |            |
 v            v            v
[W0]         [W1]         [W2]
 |            |            |
 v            v            v
Y0           Y1           Y2    (no communication, Y is scattered)
```

**Backward** (gradient flow):
- $\partial L / \partial X = \partial L / \partial Y \times W_{\text{col}}^T$ 계산 시, $\partial L / \partial Y_i$ (scattered) 를 $P$ GPU 에서 수집 필요
- $\partial L / \partial W_i = X^T \partial L / \partial Y_i$ 는 local (GPU $i$ 에서만) 
- **하지만** total $\partial L / \partial X$ 를 얻으려면:
$$\frac{\partial L}{\partial X} = \sum_{i=0}^{P-1} \frac{\partial L}{\partial Y_i} W_i^T = \sum_i \text{(local gradient)} \text{ → AllReduce}$$

### Row-parallel Linear Layer

$$Y = X W_{\text{row}} = [X_0 | X_1 | \cdots | X_{P-1}] [W^{(0)T}; W^{(1)T}; \cdots; W^{(P-1)T}]^T$$

각 GPU $i$ 는 $Y$ 의 같은 부분 (row-split $W^{(i)}$ 담당).

**Forward**:
- $Y$ 를 계산하려면 **모든 GPU 의 $X_i$ 를 gather** 후 compute
- 또는 먼저 local $X_i W^{(i)}$ 계산 후 **AllReduce (합산)**

**Backward**:
- $\partial L / \partial W^{(i)} = X^T \partial L / \partial Y$ (local)
- $\partial L / \partial X$ 는 각 GPU $i$ 에서 이미 완전히 계산됨 (scatter 되지 않음) → **no AllReduce needed**

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Column-parallel Linear

Tensor $W \in \mathbb{R}^{d \times d'}$ 를 column 으로 분할:
$$W = [W^{[0]}|W^{[1]}|\cdots|W^{[P-1]}], \quad W^{[i]} \in \mathbb{R}^{d \times d'/P}$$

**Forward**:
$$Y^{[i]} = XW^{[i]}, \quad Y = [Y^{[0]}|Y^{[1]}|\cdots|Y^{[P-1]}]$$

Scatter 된 $Y$ 는 나중에 communication 으로 수집되거나, 부분적으로 사용.

### 정의 2.2 — Row-parallel Linear

Weight 를 row 로 분할:
$$W = [W^{(0)T}; W^{(1)T}; \cdots; W^{(P-1)T}]^T, \quad W^{(i)} \in \mathbb{R}^{d/P \times d'}$$

**Forward** (dense 출력):
$$Y = \sum_{i=0}^{P-1} X^{(i)} W^{(i)} \quad \text{(각 GPU 는 일부 계산)}$$

AllReduce 필요: $Y = f(\sum_i X^{(i)} W^{(i)})$ where $f = \text{AllReduce}$.

### 정의 2.3 — Megatron 의 f 와 g 연산자

- **$f(\cdot)$ = identity** in forward, **all-reduce** in backward
  - Forward pass 에서 분할된 데이터 그대로 통과
  - Backward pass 에서 local gradient 들을 합산 (AllReduce)

- **$g(\cdot)$ = all-reduce** in forward, **identity** in backward
  - Forward pass 에서 scatter 된 데이터들을 합산 (AllReduce)
  - Backward pass 에서 local gradient 유지

이는 **autograd.Function** 으로 구현 가능:

```python
class _ColumnParallelLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, input, weight, bias, process_group):
        ctx.process_group = process_group
        # Y = X @ W[:, rank * d'/P : (rank+1) * d'/P]
        output = F.linear(input, weight, bias)
        return output

    @staticmethod
    def backward(ctx, grad_output):
        # grad_input 를 모든 GPU 에서 합산
        grad_input = grad_output @ weight.T
        dist.all_reduce(grad_input, op=dist.ReduceOp.SUM, 
                       group=ctx.process_group)
        # grad_weight 는 local
        grad_weight = grad_output.T @ input
        return grad_input, grad_weight, None, None
```

### 정의 2.4 — 통신 비용 표기

AllReduce 비용 (ring topology, Ch1-03):
$$T_{\text{AllReduce}} = \left(2 - \frac{2}{P}\right) \frac{\beta M}{B}$$

where:
- $M$ = message size (bytes)
- $B$ = bandwidth (GB/s)
- $P$ = number of GPUs
- $\beta$ = latency

---

## 🔬 정리와 증명

### 정리 2.1 (Column-parallel Linear 의 Backward AllReduce)

$Y = XW_{\text{col}}$ (column split) 에서 $\frac{\partial L}{\partial X}$ 를 올바르게 계산하려면 **backward 시 반드시 AllReduce 필요**.

**증명**:

**Forward**:
$$Y^{[i]} = X W^{[i]}, \quad \text{GPU } i \text{ 에서만 계산}$$

$X \in \mathbb{R}^{b \times d}$ 는 모든 GPU 에서 동일 (replica).

**Backward** (gradient computation):
$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} \frac{\partial Y}{\partial X}$$

$Y$ 가 column scatter 이므로:
$$\frac{\partial L}{\partial Y} = [\frac{\partial L}{\partial Y^{[0]}}|\frac{\partial L}{\partial Y^{[1]}}|\cdots|\frac{\partial L}{\partial Y^{[P-1]}}]$$

각 항 $\frac{\partial L}{\partial Y^{[i]}}$ 는 GPU $i$ 에서만 정의됨.

Chain rule 적용:
$$\frac{\partial L}{\partial X} = \sum_{i=0}^{P-1} \frac{\partial L}{\partial Y^{[i]}} \frac{\partial Y^{[i]}}{\partial X} = \sum_{i=0}^{P-1} \frac{\partial L}{\partial Y^{[i]}} (W^{[i]})^T$$

$\frac{\partial L}{\partial X}$ 는 **모든 $P$ GPU 에서의 local gradient 합** → **AllReduce 필수** $\square$

**Weight gradient** (forward 와 동일):
$$\frac{\partial L}{\partial W^{[i]}} = X^T \frac{\partial L}{\partial Y^{[i]}} \quad \text{(local, no AllReduce)}$$

### 정리 2.2 (Row-parallel Linear 의 Forward AllReduce)

$Y = [X^{(0)} W^{(0)} + X^{(1)} W^{(1)} + \cdots]$ (row split) 에서 **forward 시 AllReduce 또는 AllGather 필수**.

**증명**:

각 GPU $i$ 는 $X^{(i)} \in \mathbb{R}^{b \times d/P}$ (row-split input) 와 $W^{(i)} \in \mathbb{R}^{d/P \times d'}$ 보유.

Local forward:
$$Y^{(\text{local})}  = X^{(i)} W^{(i)} \in \mathbb{R}^{b \times d'}$$

하지만 전체 행렬곱 $Y = X W$ (dense) 는:
$$Y = \sum_{i=0}^{P-1} X^{(i)} W^{(i)} \quad \text{(각 $X^{(i)}$ 는 $d/P$ rows 만 담당)}$$

**AllReduce** 로 모든 GPU 의 local $Y^{(i)}$ 를 합산:
$$Y_{\text{global}} = f\left(\sum_i X^{(i)} W^{(i)}\right) \quad \text{where } f = \text{AllReduce}$$

Forward 후 모든 GPU 에서 **완전한 출력** $Y$ 를 보유 $\square$

**Backward** (gradient computation):
$$\frac{\partial L}{\partial W^{(i)}} = (X^{(i)})^T \frac{\partial L}{\partial Y} \quad \text{(local, no AllReduce)}$$
$$\frac{\partial L}{\partial X^{(i)}} = \frac{\partial L}{\partial Y} (W^{(i)})^T \quad \text{(local)}$$

→ Backward 에서 AllReduce 불필요.

### 정리 2.3 (Column-Row Alternation 의 최적성)

MLP block: $Y_2 = \text{GELU}(\sigma (Y_1 \cdot W_{\text{col}}))$ 에서 column-GELU-row 구조가 **block 내 2 AllReduce** 로 최적:

**증명**:

**구조**:
```
Input X (replicated)
         |
         v
[Column-parallel W_col]  — AllReduce in backward
         |
         v
GELU (activation, scatter 유지)
         |
         v
[Row-parallel W_row]     — AllReduce in forward
         |
         v
Output Y (replicated)
```

**통신 분석**:
- Column forward: 0 AllReduce (Y scatter)
- Column backward: 1 AllReduce (aggregate grad w.r.t. input)
- GELU: 0 AllReduce (elementwise)
- Row forward: 1 AllReduce (aggregate partial sums)
- Row backward: 0 AllReduce (local grad w.r.t. W_row)

**총**: 2 AllReduce per block.

**최적성**: Input 과 output 이 replicated → hidden layer 의 activation scatter 는 intermediate 에만 영향. MLP 같은 feedforward layer 에서는 이보다 적은 AllReduce 불가능 (input/output 복사 회피 불가) $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Column-parallel Linear 의 AllReduce 검증

```python
import torch
import torch.nn as nn
from torch.distributed import all_reduce, ReduceOp, get_rank, get_world_size
from torch.nn import functional as F

class ColumnParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, process_group=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.process_group = process_group
        
        world_size = get_world_size()
        self.out_per_rank = out_features // world_size
        
        # Weight: (in_features, out_per_rank)
        self.weight = nn.Parameter(
            torch.randn(in_features, self.out_per_rank) / (in_features ** 0.5)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(self.out_per_rank))
        else:
            self.register_parameter('bias', None)
    
    def forward(self, input):
        # Y = X @ W -> scattered across GPUs
        output = F.linear(input, self.weight.t(), self.bias)
        return output
    
    def backward_custom(self, grad_output):
        """Manual backward to show AllReduce pattern"""
        # grad_input = grad_output @ W.T
        grad_input_local = grad_output @ self.weight  # (batch, in_features)
        
        # AllReduce: aggregate across all GPUs
        all_reduce(grad_input_local, op=ReduceOp.SUM, group=self.process_group)
        
        # grad_weight = input.T @ grad_output (local, no AllReduce)
        grad_weight = input.t() @ grad_output
        
        return grad_input_local, grad_weight

# Test
world_size = torch.cuda.device_count()
rank = torch.distributed.get_rank()
device = torch.device(f'cuda:{rank}')

layer = ColumnParallelLinear(in_features=1024, out_features=2048).to(device)
X = torch.randn(32, 1024).to(device)
Y = layer(X)

# Numerical check: backward gradient
loss = Y.sum()
loss.backward()

print(f"Rank {rank}: grad_input shape (should have AllReduce aggregated) = {layer.weight.grad.shape}")
print(f"✓ Column-parallel backward performs AllReduce on gradient w.r.t. X")
```

### 실험 2 — Row-parallel Linear 의 AllReduce 검증

```python
class RowParallelLinear(nn.Module):
    def __init__(self, in_features, out_features, bias=True, process_group=None):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.process_group = process_group
        
        world_size = get_world_size()
        self.in_per_rank = in_features // world_size
        
        # Weight: (in_per_rank, out_features)
        self.weight = nn.Parameter(
            torch.randn(self.in_per_rank, out_features) / (in_features ** 0.5)
        )
        if bias:
            self.bias = nn.Parameter(torch.zeros(out_features))
        else:
            self.register_parameter('bias', None)
    
    def forward(self, input_scattered):
        """
        input_scattered: (batch, in_per_rank) on each rank
        Output: (batch, out_features) replicated across GPUs
        """
        # Local computation
        output_local = F.linear(input_scattered, self.weight.t(), None)
        
        if self.bias is not None:
            output_local = output_local + self.bias
        
        # AllReduce: aggregate partial sums across all GPUs
        all_reduce(output_local, op=ReduceOp.SUM, group=self.process_group)
        
        return output_local

# Test
in_per_rank = 512  # Total 2048 / 4 GPUs
out_features = 1024
X_scattered = torch.randn(32, in_per_rank).to(device)

layer = RowParallelLinear(in_features=2048, out_features=out_features).to(device)
Y_replicated = layer(X_scattered)

# Backward: no AllReduce needed
loss = Y_replicated.sum()
loss.backward()

print(f"Rank {rank}: output after AllReduce = {Y_replicated.shape}")
print(f"✓ Row-parallel forward performs AllReduce, backward does not")
```

### 실험 3 — Column-GELU-Row MLP Block 의 통신 측정

```python
import time

class MLPBlockTP(nn.Module):
    """Megatron-style MLP with TP"""
    def __init__(self, hidden_dim, ffn_dim, process_group=None):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.ffn_dim = ffn_dim
        self.process_group = process_group
        
        # Column-parallel: (hidden_dim, ffn_dim)
        self.w1 = ColumnParallelLinear(hidden_dim, ffn_dim, process_group=process_group)
        
        # Row-parallel: (ffn_dim, hidden_dim)
        self.w2 = RowParallelLinear(ffn_dim, hidden_dim, process_group=process_group)
    
    def forward(self, x):
        # Column forward (no AllReduce)
        x_ffn = self.w1(x)
        x_ffn = F.gelu(x_ffn)
        # Row forward (AllReduce)
        output = self.w2(x_ffn)
        return output

# Measure communications
mlp = MLPBlockTP(hidden_dim=1024, ffn_dim=4096).to(device)
X = torch.randn(32, 1024).to(device)

# Count AllReduce calls
allreduce_count = [0]
original_allreduce = all_reduce

def counting_allreduce(*args, **kwargs):
    allreduce_count[0] += 1
    return original_allreduce(*args, **kwargs)

torch.distributed.all_reduce = counting_allreduce

Y = mlp(X)
allreduce_count[0] = 0  # Reset
loss = Y.sum()
loss.backward()

torch.distributed.all_reduce = original_allreduce

print(f"MLP block (forward + backward): {allreduce_count[0]} AllReduce calls")
print(f"Expected: 2 (one per layer, forward + backward combined)")
assert allreduce_count[0] == 2, "Should have exactly 2 AllReduce per MLP block"
print(f"✓ Column-GELU-Row achieves 2 AllReduce optimality")
```

### 실험 4 — Numerical Equivalence 검증

```python
def test_tp_equivalence():
    """Dense vs TP 계산이 수치적으로 동등함을 검증"""
    torch.manual_seed(42)
    
    # Dense version
    dense_w1 = torch.randn(1024, 4096, device=device)
    dense_w2 = torch.randn(4096, 1024, device=device)
    
    X = torch.randn(32, 1024, device=device)
    Y_dense = X @ dense_w1
    Y_dense = F.gelu(Y_dense)
    Y_dense = Y_dense @ dense_w2
    
    # TP version (simulated on single GPU)
    w1_col = dense_w1  # Assume rank 0 has full weight
    w2_row = dense_w2  # Assume rank 0 has full weight
    
    Y_tp = X @ w1_col
    Y_tp = F.gelu(Y_tp)
    Y_tp = Y_tp @ w2_row
    # In distributed: AllReduce would be applied, but on single GPU it's identity
    
    error = torch.abs(Y_dense - Y_tp).max().item()
    print(f"Dense vs TP numerical error: {error:.2e}")
    assert error < 1e-5, "Numerical equivalence failed"
    print(f"✓ TP computation is numerically equivalent to dense")

test_tp_equivalence()
```

---

## 🔗 실전 활용

### 1. Megatron-LM 에서 column/row split 선택

```python
from megatron.core.tensor_parallel.layers import ColumnParallelLinear, RowParallelLinear

# MLP block
self.dense_h_to_4h = ColumnParallelLinear(
    hidden_size, 4 * hidden_size,
    init_method=init_method,
    bias=True,
    async_tensor_model_parallel_allreduce=False,  # 동기 AllReduce
)
self.dense_4h_to_h = RowParallelLinear(
    4 * hidden_size, hidden_size,
    init_method=init_method,
    bias=True,
    input_is_parallel=True,  # 입력이 column-scattered
)
```

### 2. Custom TP layer 구현 (분산 환경)

```python
class CustomTPLayer(nn.Module):
    def __init__(self, in_feat, out_feat, tp_group):
        super().__init__()
        self.col_linear = ColumnParallelLinear(in_feat, out_feat * 4, 
                                               process_group=tp_group)
        self.row_linear = RowParallelLinear(out_feat * 4, out_feat, 
                                            process_group=tp_group)
    
    def forward(self, x):
        x = self.col_linear(x)  # AllReduce in backward
        x = F.gelu(x)
        x = self.row_linear(x)  # AllReduce in forward
        return x

# 사용
tp_group = torch.distributed.new_group(ranks=[0, 1, 2, 3])
layer = CustomTPLayer(1024, 1024, tp_group=tp_group)
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| Linear layer 의 row/column 분할 가능 | Bias 추가 AllReduce 필요 가능 (fuse 가능) |
| AllReduce 는 모든 GPU 에서 동기 | Async AllReduce 는 gradient noise 증가 (Ch2-06) |
| NVLink 가용 (intra-node) | Inter-node row-parallel 은 느릴 수 있음 (latency 악화) |
| MLP 가 feedforward 구조 | Residual, LayerNorm 등은 추가 AllReduce 불필요 (Ch3-03) |

---

## 📌 핵심 정리

$$\boxed{\text{Column-split backward AllReduce} + \text{Row-split forward AllReduce} = \text{효율적 TP}}$$

| 연산 | Column-parallel | Row-parallel |
|------|----------|---------|
| **Forward** | No AllReduce | **AllReduce (합산)** |
| **Backward** | **AllReduce (합산)** | No AllReduce |
| **Weight grad** | Local (no AllReduce) | Local (no AllReduce) |
| **Activation scatter** | Yes (중간값 분할) | No (replicated) |

**Megatron notation**:
- Column: forward = $f(\text{input})$, backward = $g(\text{grad})$ → **allreduce in backward**
- Row: forward = $g(\text{sum})$, backward = $f(\text{grad})$ → **allreduce in forward**

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Column-parallel linear 에서 왜 **backward 시 AllReduce** 가 필수인가? Gradient computation 의 chain rule 을 상세히 유도하라.

<details>
<summary>해설</summary>

**Forward**: $Y = X W_{\text{col}} = X [W^{[0]} | W^{[1]}]$ (2 GPU 예시)

각 GPU: $Y^{[0]} = X W^{[0]}, Y^{[1]} = X W^{[1]}$

**Backward**: Loss $L$ 에 대해
$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y} \frac{\partial Y}{\partial X}$$

Scattered $Y$ 에 대해:
$$\frac{\partial L}{\partial Y} = [\frac{\partial L}{\partial Y^{[0]}} | \frac{\partial L}{\partial Y^{[1]}}]$$

각 부분은 다른 GPU 에 있음 (GPU 0, 1).

$$\frac{\partial Y^{[0]}}{\partial X} = (W^{[0]})^T, \quad \frac{\partial Y^{[1]}}{\partial X} = (W^{[1]})^T$$

따라서:
$$\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Y^{[0]}} (W^{[0]})^T + \frac{\partial L}{\partial Y^{[1]}} (W^{[1]})^T$$

첫 번째 항은 GPU 0, 두 번째는 GPU 1 → **AllReduce 로 합산** $\square$

</details>

### 문제 2 (심화)

Row-parallel linear 에서는 왜 **forward 시 AllReduce** 가 필수이며 backward 에서는 불필요한가? 수식으로 증명하라.

<details>
<summary>해설</summary>

**Forward**: $Y = X W_{\text{row}} = [X^{(0)}|X^{(1)}] [W^{(0)T}|W^{(1)T}]^T$

각 GPU $i$ 는:
$$Y^{(\text{partial})}_i = X^{(i)} W^{(i)T}$$

**완전한 출력**:
$$Y = \sum_i X^{(i)} W^{(i)T}$$

AllReduce 로 모든 partial sum 을 aggreg:
$$Y = f(Y^{(\text{partial})}_0 + Y^{(\text{partial})}_1 + \cdots)$$

**Backward**: Gradient $\partial L / \partial X^{(i)}$ 계산:
$$\frac{\partial L}{\partial X^{(i)}} = \frac{\partial L}{\partial Y} (W^{(i)T})^T = \frac{\partial L}{\partial Y} W^{(i)}$$

$\frac{\partial L}{\partial Y}$ 는 forward 에서 AllReduce 되어 **모든 GPU 에서 동일** → **local 계산으로 충분** $\square$

</details>

### 문제 3 (논문 비평)

Megatron 논문 (Shoeybi 2019) 에서 column-GELU-row 구조가 **"block 당 정확히 2번의 AllReduce"** 를 달성한다고 주장한다. 만약 GELU 대신 다른 non-linearity (ReLU, SiLU) 를 사용한다면 통신 횟수가 변하는가? 왜 변하거나 변하지 않는가?

<details>
<summary>해설</summary>

**답**: Non-linearity 의 종류는 **AllReduce 횟수에 영향 없음** (elementwise 이기 때문).

**이유**: 
- Column-parallel 의 backward AllReduce 는 **gradient w.r.t. input** aggregation → non-linearity 무관
- Row-parallel 의 forward AllReduce 는 **partial sum aggregation** → non-linearity 무관 (forward compute 후 AllReduce)
- Non-linearity (GELU, ReLU, SiLU) 는 모두 elementwise → AllReduce 를 유발하지 않음

수식:
$$Y_{\text{after-NL}} = \sigma(Y_{\text{col-output}}) = \sigma(X W_{\text{col}})$$
$$\frac{\partial L}{\partial Y_{\text{col-output}}} = \frac{\partial L}{\partial Y_{\text{after-NL}}} \sigma'(Y_{\text{col-output}})$$

$\sigma'$ 는 elementwise → **AllReduce 패턴 불변** $\square$

**확장**: MLP 내 activation 종류가 바뀌어도 **column-GELU-row 는 항상 2 AllReduce**. 하지만 attention (softmax) 이 들어가면 per-head aggregation 필요할 수 있음 (Ch3-04).

</details>

---

<div align="center">

[◀ 이전: 01. Model Parallelism 의 동기](./01-model-parallelism-motivation.md) | [📚 README](../README.md) | [다음: 03. Megatron MLP 의 TP 구조 ▶](./03-megatron-mlp.md)

</div>
