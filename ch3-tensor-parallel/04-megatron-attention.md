# 04. Megatron Attention 의 TP 구조: Head Partition 의 정당화

## 🎯 핵심 질문

- Multi-head attention 을 TP 로 분할할 때, **왜 head 를 기준으로 partition 하는 것이 자연스러운가?**
- QKV projection (column-parallel) 과 output projection (row-parallel) 의 **통신 패턴을 수학으로 명확히** 할 수 있는가?
- Head 수가 TP degree 로 나누어떨어질 필요가 있는가? (e.g., 70B: 8 head, TP=2, TP=4, TP=8 가능?)
- Softmax 와 attention score computation 에서 **AllReduce 가 필요한가?** (수식 증명)

---

## 🔍 왜 Attention Head Partition 이 핵심인가

**Multi-head attention 의 구조** (standard transformer):
$$\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_h}}\right) V$$

각 head 는 **독립적인 QKV 계산** → **자연스러운 parallelism**.

LLaMA/Llama-2 구조:
- num_heads = 32 (70B), 8 (7B)
- head_dim = hidden / num_heads = 4096 / 32 = 128

**TP 없이 (DP only)**: 모든 GPU 에서 전체 32 head 계산 → AllAttention activation memory 증가

**TP with head partition**: 각 GPU 가 **num_heads / P** 개 head 담당 → activation **1/P 감소**, per-head 계산 **완전 독립**.

| 설정 | Per-GPU heads | QKV size | Attention mem |
|------|------------|---------|---------|
| DP (N=8, TP=1) | 32 | $32 \times 128 \times s$ | Full |
| **TP=2** | **16** | **$16 \times 128 \times s$** | **~1/2** |
| **TP=4** | **8** | **$8 \times 128 \times s$** | **~1/4** |

---

## 📐 수학적 선행 조건

- **Ch3-02/03**: Column-parallel / Row-parallel 의 forward/backward AllReduce
- **Multi-head attention 공식**: QKV 각각 독립적 계산, softmax 는 per-sample global
- **Linear Algebra**: Head projection 을 matrix partition 으로 표현
- **Attention mechanism**: softmax 의 numerical stability 고려

---

## 📖 직관적 이해

### Multi-head Attention 의 분할 가능성

```
Standard (non-TP):
Input X (batch, seq, hidden)
    |
    +---- Q = X W_Q (batch, seq, hidden)
    |
    +---- K = X W_K (batch, seq, hidden)
    |
    +---- V = X W_V (batch, seq, hidden)
    |
    v
Reshape to heads: (batch, seq, num_heads, head_dim)
    |
    v
Compute scores: scores = Q @ K.T / sqrt(d) (per head)
    |
    v
Softmax + Attn: attn = softmax(scores) @ V (per head)
    |
    v
Concat heads: (batch, seq, hidden)
    |
    v
Output projection: Out = concat(...) @ W_O (batch, seq, hidden)
```

### TP with Head Partition

```
GPU 0 (head 0-7)       GPU 1 (head 8-15)       ...
    |                      |
    v                      v
Q0 = X W_Q^{[0]}       Q1 = X W_Q^{[1]}        (column-parallel QKV)
K0 = X W_K^{[0]}       K1 = X W_K^{[1]}
V0 = X W_V^{[0]}       V1 = X W_V^{[1]}
    |                      |
    v                      v
Attention per head: independently computed
Score0 = Q0 @ K0.T     Score1 = Q1 @ K1.T
    |                      |
    v                      v
Attn0 = softmax(Score0) @ V0
Attn1 = softmax(Score1) @ V1
    |                      |
    v                      v
Output each head:
O0 = Attn0 @ W_O^{[0]}  O1 = Attn1 @ W_O^{[1]}  (row-parallel output)
    |                      |
    v                      v
AllReduce: Gather outputs + sum
    |
    v
Final output (replicated)
```

**핵심**: 각 GPU 의 QKV 와 attention 계산이 **완전히 독립적** → AllReduce 는 output projection 시에만!

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Multi-head Attention

$H$ 개 head, hidden dimension $d_h = d / H$:

$$Q = X W_Q, \quad K = X W_K, \quad V = X W_V$$

각 head $i$ (i=0, ..., H-1):
$$\text{head}_i = \text{Attention}(Q_i, K_i, V_i) = \text{softmax}\left(\frac{Q_i K_i^T}{\sqrt{d_h}}\right) V_i$$

최종 output:
$$\text{Out} = \text{concat}(\text{head}_0, \text{head}_1, \ldots) W_O$$

### 정의 4.2 — Head-partitioned TP

TP degree $P$, head 수 $H = m \times P$ (where $m = H / P$):

각 GPU (rank $r$) 는 **$m$ 개 head** 담당:

**QKV projection (column-parallel)**:
$$W_Q = [W_Q^{[0]} | W_Q^{[1]} | \cdots | W_Q^{[P-1]}]$$
$$W_Q^{[r]} \in \mathbb{R}^{d \times (m \cdot d_h)}, \quad Q^{[r]} = X W_Q^{[r]}$$

각 GPU 는 **$m \times d_h$ 크기의 partial QKV** 계산.

**Per-head attention (local)**:
$$\text{head}_i^{[r]} = \text{softmax}\left(\frac{Q_i^{[r]} (K_i^{[r]})^T}{\sqrt{d_h}}\right) V_i^{[r]}, \quad i \in [m \times r, m \times (r+1))$$

**Output projection (row-parallel)**:
$$W_O = [W_O^{(0)T}; W_O^{(1)T}; \cdots; W_O^{(P-1)T}]^T$$
$$W_O^{(r)} \in \mathbb{R}^{(m \cdot d_h) \times d}$$

AllReduce 로 output 수집:
$$\text{Out} = f\left(\sum_{r=0}^{P-1} \text{concat}(\text{head}_i^{[r]}) W_O^{(r)}\right)$$

### 정의 4.3 — Softmax 의 AllReduce-free 특성

Softmax 는 per-sample 기준 (각 query position 에 대해):
$$\text{softmax}(x_i)_j = \frac{\exp(x_i^j)}{\sum_k \exp(x_i^k)}$$

Head 분할 후:
- 각 head 의 softmax 는 **다른 head 의 score 와 무관**
- GPU 0 이 head 0의 softmax 계산, GPU 1 이 head 1의 softmax 계산
- **AllReduce 불필요** (각자 독립적 softmax)

→ **Softmax 는 head 간 communication-free** $\square$

---

## 🔬 정리와 증명

### 정리 4.1 (Head-partitioned Attention 의 AllReduce)

Multi-head attention 을 head-partition TP 로 분할할 때:
1. QKV projection forward: **AllReduce 없음** (column-parallel output scattered)
2. Attention score & softmax: **AllReduce 없음** (per-head 독립)
3. Attention output projection backward: **AllReduce 필요** (row-parallel)

**총 AllReduce: QKV backward (1회) + output forward (1회) = 2회**

**증명**:

**Forward pass**:

Column-parallel QKV:
$$Q^{[r]} = X W_Q^{[r]}, \quad K^{[r]} = X W_K^{[r]}, \quad V^{[r]} = X W_V^{[r]}$$

각 GPU $r$ 은 local 에서 head $m \times r$ 부터 $m \times (r+1)-1$ 까지 attention 계산:
$$\text{score}^{[r]} = Q^{[r]} (K^{[r]})^T / \sqrt{d_h}$$
$$\text{attn}^{[r]} = \text{softmax}(\text{score}^{[r]}) V^{[r]}$$

**AllReduce 발생 지점 (forward)**:
- QKV forward: column-parallel → output scattered → **no AllReduce**
- Attention score: per-head 독립 → **no AllReduce**
- Softmax: per-head 기준, 다른 head score 무관 → **no AllReduce**

→ **Forward 에서 AllReduce 0회**

**Backward pass**:

Column-parallel backward (QKV gradient):
$$\bar{X}_{\text{QKV}} = \bar{Q} (W_Q^{[r]})^T + \bar{K} (W_K^{[r]})^T + \bar{V} (W_V^{[r]})^T$$

각 GPU 의 local gradient 를 합산:
$$\bar{X} = f\left(\sum_{r=0}^{P-1} \bar{X}_{\text{QKV}}^{[r]}\right) \quad \Rightarrow \text{AllReduce 1회}$$

Row-parallel backward (output projection gradient):
$$\bar{\text{Attn}} = \bar{\text{Out}} (W_O^{(r)})^T, \quad \bar{W}_O^{(r)} = \text{Attn}^T \bar{\text{Out}}$$

**AllReduce 발생 지점 (backward)**:
- Output forward 에서 AllReduce (forward, 아직 counting 중)
- 따라서 이미 counting 완료

**Forward counting**: Row-parallel output projection forward:
$$\text{Out} = f\left(\sum_r \text{Attn}^{[r]} W_O^{(r)}\right) \quad \Rightarrow \text{AllReduce 1회}$$

**Total**: QKV backward AllReduce (1) + output forward AllReduce (1) = **2회** $\square$

### 정리 4.2 (Head Dimension 과 TP degree 의 관계)

Stable head-partition TP 을 위해, TP degree $P$ 는 **head 수 $H$ 의 약수** 여야 함:

$$P | H \quad \Rightarrow \quad \text{per-GPU heads} = H / P \in \mathbb{Z}$$

**증명**:

Column-parallel QKV 에서:
$$W_Q \in \mathbb{R}^{d \times d}, \quad d = \text{hidden\_size}$$

Head partition:
$$Q = [Q_0; Q_1; \cdots; Q_{H-1}], \quad Q_i \in \mathbb{R}^{b \times s \times d_h}$$

Column split 후:
$$W_Q^{[r]} \in \mathbb{R}^{d \times (m \cdot d_h)}, \quad m = H / P$$

$m$ 이 정수여야 weight 분할이 정확함.

예외: padding 사용
- $H = 9, P = 4$ → padding to 12 heads (3 dummy)
- 메모리 낭비, 계산 낭비 → 비추천

→ **$P | H$ 필수 조건** $\square$

### 정리 4.3 (Softmax 가 AllReduce-free 인 이유)

Softmax 의 정의:
$$\sigma(s_i)_j = \frac{\exp(s_i^j)}{\sum_k \exp(s_i^k)}, \quad i = \text{query idx}, j = \text{head idx}$$

Attention score $s_i^j = Q_i^j (K^j)^T$ 는 head $j$ 에만 의존:
$$\text{softmax}(\text{score}^{[r]}) = \text{softmax}(Q^{[r]} (K^{[r]})^T)$$

**Key insight**: softmax 의 분모 $\sum_k$ 는 **같은 head 내 positions** 에 대한 합:
$$Z_i = \sum_j \exp(Q_i^j K_j^T / \sqrt{d_h}) \quad \text{(fixed head, sum over keys)}$$

이는 **다른 head 의 score 와 독립** → 각 GPU 가 자신의 head에 대해 **독립적으로 softmax 계산 가능** $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Head-partitioned QKV projection

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class MultiHeadAttentionTP(nn.Module):
    """TP head-partition attention"""
    def __init__(self, hidden_size, num_heads, tp_group=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.tp_group = tp_group
        
        # Get TP info
        world_size = torch.distributed.get_world_size(tp_group) if tp_group else 1
        rank = torch.distributed.get_rank(tp_group) if tp_group else 0
        
        # Head partition
        self.heads_per_rank = num_heads // world_size
        self.q_proj_dim = self.heads_per_rank * self.head_dim
        
        # Column-parallel QKV
        self.q_proj = nn.Linear(hidden_size, self.q_proj_dim, bias=True)
        self.k_proj = nn.Linear(hidden_size, self.q_proj_dim, bias=True)
        self.v_proj = nn.Linear(hidden_size, self.q_proj_dim, bias=True)
        
        # Row-parallel output
        self.out_proj = nn.Linear(self.q_proj_dim, hidden_size, bias=True)
    
    def forward(self, x):
        batch_size, seq_len, _ = x.shape
        
        # QKV: column-parallel (scattered output)
        Q = self.q_proj(x)  # (batch, seq, q_proj_dim)
        K = self.k_proj(x)
        V = self.v_proj(x)
        
        # Reshape to heads
        Q = Q.view(batch_size, seq_len, self.heads_per_rank, self.head_dim)
        K = K.view(batch_size, seq_len, self.heads_per_rank, self.head_dim)
        V = V.view(batch_size, seq_len, self.heads_per_rank, self.head_dim)
        
        # Attention (per head, local)
        # Q, K, V: (batch, seq, heads_per_rank, head_dim)
        # Scores: (batch, heads_per_rank, seq, seq)
        Q = Q.transpose(1, 2)  # (batch, heads_per_rank, seq, head_dim)
        K = K.transpose(1, 2)
        V = V.transpose(1, 2)
        
        scores = torch.matmul(Q, K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        
        # Softmax (per head, no AllReduce needed)
        attn_weights = F.softmax(scores, dim=-1)
        
        # Attention output
        attn_out = torch.matmul(attn_weights, V)  # (batch, heads_per_rank, seq, head_dim)
        
        # Reshape back
        attn_out = attn_out.transpose(1, 2)  # (batch, seq, heads_per_rank, head_dim)
        attn_out = attn_out.contiguous().view(batch_size, seq_len, -1)
        
        # Output projection: row-parallel (needs AllReduce in distributed)
        output = self.out_proj(attn_out)
        
        return output

# Test
hidden_size = 1024
num_heads = 32
batch_size = 32
seq_len = 128

attn = MultiHeadAttentionTP(hidden_size, num_heads, tp_group=None)
x = torch.randn(batch_size, seq_len, hidden_size)
y = attn(x)

print(f"Input: {x.shape}")
print(f"Output: {y.shape}")
print(f"✓ Head-partitioned attention forward pass works")
```

### 실험 2 — Head 수와 TP degree 의 제약 검증

```python
def validate_head_partition_constraint(num_heads, tp_degree):
    """TP degree 가 num_heads 를 나누는지 검증"""
    if num_heads % tp_degree != 0:
        raise ValueError(
            f"num_heads ({num_heads}) must be divisible by tp_degree ({tp_degree}). "
            f"Remainder: {num_heads % tp_degree}"
        )
    
    heads_per_rank = num_heads // tp_degree
    print(f"num_heads={num_heads}, tp_degree={tp_degree} ✓")
    print(f"  → heads_per_rank = {heads_per_rank}")
    return heads_per_rank

# Test cases
test_cases = [
    (32, 1),  # No TP
    (32, 2),  # 32 / 2 = 16
    (32, 4),  # 32 / 4 = 8
    (32, 8),  # 32 / 8 = 4
    (8, 2),   # 8 / 2 = 4
    (9, 2),   # 9 % 2 != 0 → Error
]

for num_h, tp in test_cases:
    try:
        heads_per_rank = validate_head_partition_constraint(num_h, tp)
    except ValueError as e:
        print(f"num_heads={num_h}, tp_degree={tp} ✗")
        print(f"  → {e}")
    print()
```

### 실험 3 — Softmax 가 head 간 communication-free 임을 검증

```python
def test_softmax_independence():
    """Softmax 가 다른 head 의 score 와 독립인지 검증"""
    batch_size, seq_len, num_heads, head_dim = 32, 128, 4, 256
    
    # Mock scores for 4 heads
    scores = torch.randn(batch_size, num_heads, seq_len, seq_len)
    
    # Compute softmax: per-head (globally)
    attn_weights_global = F.softmax(scores, dim=-1)
    
    # Compute softmax: per-head (each head independently)
    attn_weights_local = []
    for h in range(num_heads):
        head_softmax = F.softmax(scores[:, h, :, :], dim=-1)
        attn_weights_local.append(head_softmax)
    
    attn_weights_local = torch.stack(attn_weights_local, dim=1)
    
    # Verify numerical equivalence
    error = (attn_weights_global - attn_weights_local).abs().max().item()
    print(f"Softmax independence check:")
    print(f"  Max error (global vs local per-head): {error:.2e}")
    assert error < 1e-5, "Softmax should be per-head independent"
    print(f"  ✓ Softmax is communication-free for head partition")

test_softmax_independence()
```

### 실험 4 — Attention + MLP 의 전체 AllReduce 카운트

```python
def count_allreduce_per_transformer_layer(num_heads=32, tp_degree=2):
    """
    Transformer layer (Attention + MLP) 의 총 AllReduce 횟수
    """
    # Attention: 2 AllReduce (QKV backward + output forward)
    attn_ar = 2
    
    # MLP: 2 AllReduce (column backward + row forward)
    mlp_ar = 2
    
    total_ar = attn_ar + mlp_ar
    
    print(f"Transformer layer (TP={tp_degree}, num_heads={num_heads}):")
    print(f"  Attention: {attn_ar} AllReduce")
    print(f"    - QKV projection backward (column-parallel)")
    print(f"    - Output projection forward (row-parallel)")
    print(f"  MLP: {mlp_ar} AllReduce")
    print(f"    - W1 backward (column-parallel)")
    print(f"    - W2 forward (row-parallel)")
    print(f"  Total: {total_ar} AllReduce per layer")
    
    return total_ar

# For a 24-layer model
num_layers = 24
per_layer_ar = count_allreduce_per_transformer_layer()
total_ar = num_layers * per_layer_ar

print(f"\n{num_layers}-layer model: {total_ar} AllReduce total")
```

---

## 🔗 실전 활용

### 1. Megatron-LM Attention TP 구현

```python
from megatron.core.tensor_parallel.layers import (
    ColumnParallelLinear, RowParallelLinear
)

class MegatronAttention(nn.Module):
    def __init__(self, hidden_size, num_heads, tp_group=None):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        
        # Column-parallel QKV
        self.qkv = ColumnParallelLinear(
            hidden_size, 3 * hidden_size,
            process_group=tp_group
        )
        
        # Row-parallel output projection
        self.out_proj = RowParallelLinear(
            hidden_size, hidden_size,
            input_is_parallel=True,
            process_group=tp_group
        )
    
    def forward(self, x):
        # QKV: scattered
        qkv = self.qkv(x)
        q, k, v = qkv.chunk(3, dim=-1)
        
        # Reshape & attention (per-head, local)
        # ... (per-head softmax computation)
        
        # Output: row-parallel with AllReduce
        out = self.out_proj(attn_out)
        return out
```

### 2. Constraint validation

```python
# In model initialization
num_heads = model_config.num_heads
tp_size = distributed_config.tensor_parallel_size

assert num_heads % tp_size == 0, (
    f"num_heads ({num_heads}) must be divisible by TP size ({tp_size}). "
    f"Either adjust TP size or adjust num_heads (e.g., pad with dummy heads)."
)

heads_per_gpu = num_heads // tp_size
print(f"TP head partition: {heads_per_gpu} heads per GPU")
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 |
|------|------|
| **Head 수가 TP degree 의 배수** | Padding (불필요한 계산) 또는 불균형 분할 필요 |
| **Softmax 는 per-head 기준** | Flash Attention (grouped query attention) 에서는 다름 (Ch6) |
| **각 head 가 완전히 독립** | Cross-attention (encoder-decoder) 는 추가 AllReduce 가능 |
| **Intra-node NVLink** | Inter-node 라면 AllReduce latency 증가 → PP 우선 |

---

## 📌 핵심 정리

$$\boxed{\text{Head-partition TP} = \text{per-head 독립 계산} + \text{2 AllReduce (QKV + output)}}$$

| 구성 | AllReduce 횟수 | Activation | 제약 |
|------|---------|--------|------|
| QKV (column) | 1 (backward) | Scattered ($d/P$) | 균등 분할 |
| Attention | 0 (per-head 독립) | Per-head local | Softmax 무관 |
| Output (row) | 1 (forward) | Replicated | - |
| **Total per attention** | **2** | **$d/P$ + output** | **$P \| H$** |

**Megatron design**:
- Attention per-head 를 서로 다른 rank 에 배치 → 각 head 의 softmax, attention 독립 실행
- QKV column, output row → backward/forward AllReduce 분리 (overlap 기회)
- MLP 와 유사한 2-AllReduce 구조 → 전체 4 AllReduce/layer (attention 2 + MLP 2)

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

Softmax 가 why "per-head 기준" 인지 수식으로 정확히 설명하라. 만약 softmax 를 "per-GPU" 로 계산한다면 어떻게 되는가?

<details>
<summary>해설</summary>

**Softmax 정의** (per query position):
$$\text{softmax}(s_i)_j = \frac{\exp(s_i^j)}{\sum_{j'} \exp(s_i^{j'})}$$

여기서:
- $i$ = query index (time step, token)
- $j$ = head index (또는 key index, context 에 따라)

**Per-head softmax**:
- 같은 $j$ (head) 내에서, 모든 key positions $i'$ 에 대해 softmax 계산
- **분모가 같은 head 의 모든 scores 에 대한 합**

**Per-GPU softmax (잘못됨)**:
- GPU 0 이 head 0-7 담당, GPU 1 이 head 8-15 담당
- GPU 0 에서 softmax 계산 시, 분모가 **GPU 0 의 head 점수들만** 포함
- GPU 1 의 head 점수는 미포함 → **잘못된 확률 분포**
- $\sum_j \text{softmax}(s_i)_j \neq 1$ (all heads) ✗

→ **Per-head softmax 는 필수**, per-GPU 는 불가능 $\square$

</details>

### 문제 2 (심화)

LLaMA 7B (8 head, hidden=4096) 를 TP=2 로 분할할 때, 각 GPU 는 **4 head** 를 담당한다. 그러나 LLaMA 70B (32 head) 를 TP=2 로 분할하면 각 GPU 는 **16 head** 를 담당한다. 두 경우 attention activation memory 의 감소 비율은 같은가? (sequence length = 2048, batch = 32 기준)

<details>
<summary>해설</summary>

**LLaMA 7B (8 head, hidden=4096, head_dim=512)**:
- Per-GPU heads: 8/2 = 4
- Attention weight matrix: $(batch, seq, 4 \times 512) = (32, 2048, 2048)$
- Activation memory: $32 \times 2048 \times 2048 \times 4 \approx 0.5$ GB (per GPU)
- Without TP: $32 \times 2048 \times 4096 \times 4 \approx 1.0$ GB (full heads)
- **감소 비율: 1/2** ✓

**LLaMA 70B (32 head, hidden=4096, head_dim=128)**:
- Per-GPU heads: 32/2 = 16
- Attention weight matrix: $(batch, seq, 16 \times 128) = (32, 2048, 2048)$
- Activation memory: $32 \times 2048 \times 2048 \times 4 \approx 0.5$ GB (per GPU)
- Without TP: $32 \times 2048 \times 4096 \times 4 \approx 1.0$ GB
- **감소 비율: 1/2** ✓

**결론**: **감소 비율은 같다 (1/TP degree)**. Hidden dimension 이 바뀌어도 TP=2 라면 activation 은 항상 1/2.

이유: Attention 활성화 크기는 $(batch, seq, hidden)$ 에 비례. TP 분할 시 각 GPU 는 hidden/TP 만 처리 → 활성화도 1/TP 감소 $\square$

</details>

### 문제 3 (논문 비평)

Shoeybi et al. (2019) Megatron-LM 은 "attention 도 2 AllReduce" 를 달성한다고 하지만, 실제로 cross-attention (encoder-decoder models, e.g., T5) 을 고려하면 어떻게 되는가? Cross-attention 에서는 V (encoder) 가 다른 head 에서 올 수 있는데, 이 경우 AllReduce 패턴이 변하는가?

<details>
<summary>해설</summary>

**Self-attention** (Megatron design):
- Q, K, V 모두 같은 input 에서 column-parallel
- Per-head 독립 (head 간 AllReduce X)
- 2 AllReduce (QKV backward + output forward)

**Cross-attention** (encoder-decoder):
- Q: decoder (column-parallel)
- K, V: encoder (다른 모델, 또는 frozen → cache 됨)

**경우 1: K, V 도 column-parallel QKV 형태**
- Q (decoder): column-scatter
- K, V (encoder): column-scatter (다른 위치에서)
- Per-head attention 여전히 독립
- 하지만 K, V 의 source 가 다름 → communication pattern 추가 필요 가능

**경우 2: K, V 가 별도 TP 로 처리**
- Encoder 와 decoder 의 TP 그룹이 다름
- K, V 를 Q 의 TP 그룹으로 broadcast (별도 AllReduce)
- **추가 AllReduce 1회**

**Megatron-LM 구현**:
- Cross-attention 은 보통 encoder output 을 **broadcast** (1 AllReduce)
- 따라서 cross-attention = **3 AllReduce** (QKV backward 1 + broadcast 1 + output forward 1)

→ **Self-attention 2, Cross-attention 3** (모델 구조에 따라 다름)

Transformer-Big (decoder-only, e.g., GPT): self-attention 만 → 2/layer
T5 (encoder-decoder): mixed → 일부 3/layer

$\square$

</details>

---

<div align="center">

[◀ 이전: 03. Megatron MLP 의 TP 구조](./03-megatron-mlp.md) | [📚 README](../README.md) | [다음: 05. TP 통신 비용 분석 ▶](./05-tp-communication-cost.md)

</div>
