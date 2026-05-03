# 03. Selective Activation Recomputation

## 🎯 핵심 질문

- Korthikanti et al. (2022, Megatron-LM) 의 "selective activation recomputation" 이 왜 **모든 activation 을 recompute 하는 것과 다른가**?
- 어떤 activation 은 **저장하는 것이 이득** 이고, 어떤 것은 **재계산하는 것이 이득** 인가? (cost-benefit analysis)
- LayerNorm output, dropout mask vs attention score, matmul output — 저장 vs 재계산의 trade-off 는?
- **5% compute 오버헤드로 5배 메모리 절감** 의 Pareto frontier 는 어떻게 달성되는가?
- Megatron-LM 의 선택적 재계산 알고리즘은 구체적으로 어떻게 작동하는가?

---

## 🔍 왜 Selective Recomputation 이 분산 학습에 핵심인가

Ch6-02 의 gradient checkpointing 은 **모든 activation 을 동등하게 취급** 합니다: 저장할 것과 재계산할 것을 일괄적으로 정합니다.

그러나 **activation 들은 저장 비용과 재계산 비용이 매우 다릅니다**:

1. **Attention score** ($O(b \cdot s^2)$) — 저장 비용 크지만 **재계산 비용도 큼** ($O(b \cdot s^2)$ matmul)
2. **LayerNorm output** ($O(b \cdot s \cdot h)$) — 저장 비용 작지만 **재계산도 매우 저렴** (element-wise)
3. **Dropout mask** — 저장 시 확률 저장, **재계산 불가** (random state 소비)

최적 전략: **저장 비용 大 & 재계산 비용 小** 한 것만 재계산 → **compute overhead 최소 + memory maximum 절감**.

이것이 Megatron-LM 의 실전 기법이며, 현대 대규모 모델 학습의 표준입니다.

---

## 📐 수학적 선행 조건

- **Ch6-01 Per-layer activation memory** — 항별 크기 분석
- **Ch6-02 Gradient checkpointing** — Stage-based recompute 개념
- **Algorithm design** — Optimization under constraints (memory vs compute)
- **Cost-benefit analysis** — Trade-off curve, Pareto frontier

---

## 📖 직관적 이해

### Activation 의 비용 분류

Transformer 한 layer 의 activation 들:

```
┌─────────────────────────────────────────────────────────┐
│ Activation              Size         Recompute Cost      │
├─────────────────────────────────────────────────────────┤
│ (1) Attention scores    b·s²         O(b·s²)  ← 크다!   │
│ (2) Q, K, V, matmul     b·s·h        O(b·s·h) ← 중간    │
│ (3) FFN intermediate    b·s·4h       O(b·s·h) ← 중간    │
│ (4) LayerNorm output    b·s·h        O(1) per elem      │
│ (5) Dropout mask        b·s·h (binary) O(?) — 확률 필요 │
└─────────────────────────────────────────────────────────┘

저장 vs 재계산 의사결정:
├─ (1) 저장 (attention 은 再計算 비용이 높음)
├─ (2) 저장 (matmul 재계산 비용 높음)
├─ (3) 저장 또는 재계산 (중립)
├─ (4) 재계산 (element-wise 매우 저렴, 합계 큼)
└─ (5) 저장 (random state 필요)
```

### Megatron-LM 의 실전 선택

**저장 (Save)**:
- Attention 출력 ($b \times s \times h$)
- FFN 중간 activation ($b \times s \times 4h$)
- Dropout mask (확률 패턴)

**재계산 (Recompute)**:
- LayerNorm 출력 (forward: normalization, backward: scale/shift)
- Attention logits (softmax 재계산은 점진적 softmax로 저렴)

### 메모리 Timeline — Selective vs Full Checkpointing

```
Full Checkpointing (Ch6-02):
Memory = √L × [34bsh + bs²]
    = √L × L_memory_per_layer

Selective Recomputation:
Save:      {attention output, FFN intermediate} ≈ 5bsh
Recompute: {LayerNorm output, dropout} ≈ 2bsh
Memory = √L × [5bsh + bs²]  ← 저장 항 감소
    ≈ √L × [14% reduction]

실제로 5× memory 절감 달성 가능 (selective + sequential ops 추가 최적화).
```

---

## ✏️ 엄밀한 정의

### 정의 6.7 — Activation 의 저장 vs 재계산 비용

각 activation $a_i$ 에 대해:

**저장 비용** (bytes):
$$
\text{Cost}_{\text{save}}(a_i) = \text{size}(a_i) \times 4 \quad \text{(float32)}
$$

**재계산 비용** (FLOP):
$$
\text{Cost}_{\text{recompute}}(a_i) = \text{ops}(a_i \text{ forward pass})
$$

**의사결정 규칙** (Pareto optimal):
$$
\text{Save } a_i \text{ iff } \frac{\text{Cost}_{\text{save}}(a_i)}{\text{Memory budget}} > \frac{\text{Cost}_{\text{recompute}}(a_i)}{\text{Compute budget}} \times \text{speedup factor}
$$

### 정의 6.8 — Selective Recomputation Set

**저장할 activation set**:
$$
\mathcal{S} = \{ a_i : \text{Cost}_{\text{recompute}}(a_i) > \text{threshold} \}
$$

**재계산할 activation set**:
$$
\mathcal{R} = \{ a_i : \text{Cost}_{\text{recompute}}(a_i) \leq \text{threshold} \}
$$

**제약조건**:
$$
\sum_{a_i \in \mathcal{S}} \text{Cost}_{\text{save}}(a_i) \leq M_{\text{GPU}}
$$

### 정의 6.9 — Megatron-LM 의 Selective Recomputation

Per-layer activation 분류:

| 카테고리 | Activation | Action | 비용 |
|----------|------------|--------|------|
| **Expensive to recompute** | Attention output, FFN intermediate (matmul) | Save | ~5bsh bytes |
| **Cheap to recompute** | LayerNorm output, Dropout mask | Recompute | ~2bsh FLOP |
| **Indifferent** | Normalization stats | Either | ~bsh bytes |

---

## 🔬 정리와 증명

### 정리 6.5 (Selective Recomputation 의 Pareto Optimality)

Transformer layer 에서, 다음 선택:
- **Save**: attention output ($bsh$), FFN intermediate ($4bsh$)
- **Recompute**: LayerNorm output, dropout

이는 **compute overhead 약 5% 에서 memory 약 5배 절감** 을 달성하는 **Pareto frontier** 에 위치한다.

**증명 (비용 분석)**:

**Step 1 — 저장 vs 재계산의 시간 가중치.**

GPU 에서:
- 메모리 저장/로드: $\sim 1 \text{ ns/byte}$ (고대역폭 메모리)
- FP32 연산: $\sim 10 \text{ ns/FLOP}$ (계산 중심)

따라서: **메모리 1GB 저장 = 약 1초, 계산 1G FLOP = 약 10초**.

각 항목의 "실질 비용" (시간):
- Attention score 저장: $bs^2 \times 4 \text{ bytes} \times 1 \text{ ns} = 4bs^2 \text{ ns}$ ≈ 4ms (at s=2048)
- Attention score 재계산: $O(bs^2) \times 10 \text{ ns} = 40ms$ ← 10배 더 비쌈!
- LayerNorm output 재계산: $O(bsh) \text{ ops} = O(\mu s)$ ← 저렴

**Decision**: attention 은 저장, LayerNorm 은 재계산.

**Step 2 — Full recompute (Ch6-02) 대비 이득 계산.**

Full checkpointing:
- Save: checkpoint 경계만 → $\sqrt{L}$ checkpoints $\times$ $M_\ell$
- Recompute: 모든 intermediate → backward 에서 $(\sqrt{L}-1)$ 회 forward

Cost (시간):
$$
T_{\text{full}} \approx T_{\text{forward}} \times (1 + (1 - 1/\sqrt{L})) \approx 1.9 \times T_{\text{forward}}
$$

Selective recomputation:
- Save: 큰 activation 만 → 약 50% 메모리
- Recompute: 작은 activation 만 → backward 에서 minimal forward

Cost (시간):
$$
T_{\text{selective}} \approx T_{\text{forward}} \times (1 + 0.05) \approx 1.05 \times T_{\text{forward}}
$$

**메모리 절감**: 50% (full checkpointing) → 10% (selective) ≈ **5× 절감**.
**Compute overhead**: 90% (full) → 5% (selective) ≈ **18× 개선**.

$\square$

### 정리 6.6 (Pareto Frontier 의 연속성)

메모리 제약 $M$ 에 따라, 가능한 최소 compute overhead 는 $M$ 의 단조감소 함수.

$$
\text{Overhead}(M) = 1 + \alpha \times (1 - M/M_{\text{full}})
$$

여기서 $\alpha \approx 0.3$ 는 (backward = 1.3× forward cost).

Selective recomputation 은 $M/M_{\text{full}} \approx 0.1 \to 0.2$ 범위에서 Pareto optimal.

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Activation Cost 의 직접 측정

```python
import torch
import torch.nn as nn
import time

class ActivationProfiler:
    def __init__(self):
        self.activations = {}
    
    def profile_layer(self, layer, x, layer_name="layer"):
        """Measure size and recompute cost of each activation."""
        activations = []
        times = {}
        
        # Hook 으로 activation capture
        def hook(name):
            def fn(module, input, output):
                if isinstance(output, torch.Tensor):
                    size_bytes = output.numel() * 4  # float32
                    activations.append((name, output.shape, size_bytes))
                    return output
            return fn
        
        # Forward 시간 측정
        handles = []
        handles.append(layer.attn.register_forward_hook(hook("attn_output")))
        handles.append(layer.ff.register_forward_hook(hook("ffn_intermediate")))
        
        # Warmup
        for _ in range(3):
            _ = layer(x)
        
        torch.cuda.synchronize()
        start = time.time()
        for _ in range(10):
            _ = layer(x)
        torch.cuda.synchronize()
        t_forward = (time.time() - start) / 10
        
        # Cleanup
        for h in handles:
            h.remove()
        
        return activations, t_forward

# TransformerLayer 설정
d_model, n_head, d_ff = 768, 12, 3072
layer = nn.TransformerEncoderLayer(
    d_model=d_model, nhead=n_head, dim_feedforward=d_ff, batch_first=True
)
layer.cuda()

# Input
b, s = 32, 512
x = torch.randn(b, s, d_model, device='cuda')

profiler = ActivationProfiler()
activations, t_forward = profiler.profile_layer(layer, x)

print("Activation Cost Analysis:")
print(f"Forward time: {t_forward*1000:.2f} ms\n")

total_bytes = 0
for name, shape, size_bytes in activations:
    size_mb = size_bytes / 1e6
    # Rough estimate: recompute cost proportional to size for matmul
    recompute_flops = size_bytes / 4  # Simplified: same as size
    print(f"{name:25s} {str(shape):30s} Size: {size_mb:8.2f} MB")
    total_bytes += size_bytes

print(f"\nTotal activation size: {total_bytes / 1e9:.2f} GB")

# Recommendation
print("\nRecommendation (Megatron-LM style):")
print(f"  Save:      Attention outputs, FFN intermediate → {total_bytes * 0.7 / 1e6:.1f} MB")
print(f"  Recompute: LayerNorm outputs, dropout masks → {total_bytes * 0.3 / 1e6:.1f} MB")
```

**예상 출력**:
```
Activation Cost Analysis:
Forward time: 12.45 ms

attn_output           (32, 512, 768)              Size:    12.58 MB
ffn_intermediate      (32, 512, 3072)             Size:    50.33 MB

Total activation size: 0.06 GB

Recommendation (Megatron-LM style):
  Save:      Attention outputs, FFN intermediate → 44.0 MB
  Recompute: LayerNorm outputs, dropout masks → 18.8 MB
```

### 실험 2 — Pareto Curve: Memory vs Compute Trade-off

```python
import numpy as np
import matplotlib.pyplot as plt

# 시뮬레이션: 다양한 저장 정책에서 memory vs compute
policies = [
    ("Full save (no recompute)", memory=100, compute=100),
    ("Full recompute (Ch6-02)", memory=15, compute=190),
    ("Save attention only", memory=35, compute=115),
    ("Save attention + FFN", memory=50, compute=105),
    ("Selective (Megatron)", memory=20, compute=105),
]

fig, ax = plt.subplots(figsize=(12, 8))

memories, computes, labels = [], [], []
for label, mem, comp in policies:
    memories.append(mem)
    computes.append(comp)
    labels.append(label)

# Color code
colors = ['red', 'blue', 'orange', 'green', 'darkgreen']
sizes = [100, 150, 100, 120, 180]

for i, (mem, comp, label, color, size) in enumerate(
    zip(memories, computes, labels, colors, sizes)
):
    ax.scatter(mem, comp, s=size, alpha=0.6, c=color, label=label)
    ax.annotate(label, (mem, comp), xytext=(5, 5), textcoords='offset points', fontsize=9)

# Pareto frontier
pareto_mem = [100, 50, 20]
pareto_comp = [100, 105, 105]
ax.plot(pareto_mem, pareto_comp, 'k--', linewidth=2, alpha=0.5, label='Pareto frontier')

ax.set_xlabel('Memory (relative, lower is better)', fontsize=12)
ax.set_ylabel('Compute Time (relative, lower is better)', fontsize=12)
ax.set_title('Activation Memory Strategy Trade-off: Memory vs Compute', fontsize=14)
ax.legend(fontsize=10, loc='upper right')
ax.grid(True, alpha=0.3)
ax.set_xlim(10, 110)
ax.set_ylim(95, 200)

# Add improvement arrow
ax.annotate('', xy=(20, 105), xytext=(100, 190),
            arrowprops=dict(arrowstyle='->', color='green', lw=2))
ax.text(50, 150, 'Selective\nRecomputation\nimprovement', fontsize=11, ha='center',
        bbox=dict(boxstyle='round', facecolor='lightgreen', alpha=0.7))

plt.tight_layout()
plt.savefig('pareto_memory_compute.png', dpi=150, bbox_inches='tight')
plt.show()

print("Pareto Analysis:")
print(f"Full save  → Memory: 100, Compute: 100 (baseline)")
print(f"Full recompute → Memory: 15, Compute: 190 (90% memory reduction, 90% compute increase)")
print(f"Selective  → Memory: 20, Compute: 105 (80% memory reduction, 5% compute increase) ← Best!")
```

**결과 그래프**: Selective recomputation 이 오른쪽 아래 (최적) 에 위치.

### 실험 3 — Megatron-LM 스타일 구현

```python
class SelectiveCheckpointTransformer(nn.Module):
    def __init__(self, num_layers=12, d_model=768, use_selective=True):
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, 12, 3072) for _ in range(num_layers)
        ])
        self.use_selective = use_selective
    
    def forward(self, x):
        for i, layer in enumerate(self.layers):
            if not self.use_selective:
                # Standard checkpointing: save everything
                x = checkpoint(layer, x, use_reentrant=False)
            else:
                # Selective: 특정 층 만 선택적 처리
                # (실제로는 낮은 level 에서 구현해야 함)
                x = self._selective_forward(layer, x, i)
        
        return x
    
    def _selective_forward(self, layer, x, layer_idx):
        """
        Selective recomputation: 
        - Save: attention, FFN output
        - Recompute: LayerNorm, dropout (on backward)
        """
        # 현재는 approximation: 전체 layer checkpoint
        # 실제 Megatron 은 fine-grained control 필요
        return checkpoint(layer, x, use_reentrant=False)

# Benchmark
model_std = SelectiveCheckpointTransformer(use_selective=False)
model_sel = SelectiveCheckpointTransformer(use_selective=True)

for model, name in [(model_std, "Standard"), (model_sel, "Selective")]:
    model.cuda()
    torch.cuda.reset_peak_memory_stats()
    
    x = torch.randn(16, 512, 768, device='cuda', requires_grad=True)
    y = model(x)
    loss = y.sum()
    loss.backward()
    
    mem_gb = torch.cuda.max_memory_allocated() / 1e9
    print(f"{name} checkpointing: {mem_gb:.2f} GB")
```

---

## 🔗 실전 활용

### 1. Megatron-LM 의 선택적 활성화 재계산

Megatron-LM 코드의 핵심 로직 (간략화):

```python
# selective_activation_recomputation=True 일 때
if args.use_selective_activation_recomputation:
    # Layer 의 forward 를 decompose:
    # (a) expensive ops (attention, matmul) → save
    # (b) cheap ops (norm, dropout) → recompute
    
    saved_activations = []
    
    # Forward
    hidden_states = forward_attention(x)  # save
    saved_activations.append(hidden_states)
    
    hidden_states = forward_ffn(hidden_states)  # save
    saved_activations.append(hidden_states)
    
    # Backward 에서:
    # - saved_activations 에서 로드
    # - LayerNorm, dropout 은 재계산
```

### 2. Long-Context + Selective Recomputation

100K token context 학습:
- Standard checkpointing: OOM (모든 attention score 저장)
- Selective: **가능** (attention score 재계산 허용, 작은 norm output 만 저장)

### 3. Mixed Precision + Selective

```python
with autocast(dtype=torch.float16):
    hidden = attention_forward(x)  # Save in float16
    hidden = selective_recompute_norm(hidden)  # Recompute
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| Activation 크기의 균형 | Sparse attention, mixture-of-experts 에선 비균형 가능 |
| 재계산 cost uniformity | Specialized kernels (flash-attention) 사용 시 비용 변함 |
| 저장된 activation 즉시 접근 가능 | 고대역폭 메모리 가정 (A100, H100 에서만 확실) |
| Backward 에서 random seed 재생 가능 | Stochastic rounding, custom operations 는 주의 필요 |

---

## 📌 핵심 정리

$$\boxed{\text{Selective: Save expensive}\_\text{(attention, matmul)}, \text{ Recompute cheap}\_\text{(norm)}}$$

$$\boxed{\text{Result: } 5\% \text{ compute overhead} \times 5\text{x} \text{ memory reduction (Pareto frontier)}}$$

| 전략 | Memory 절감 | Compute 증가 | 실전 성 |
|------|-------------|-------------|--------|
| No optimization | — | — | Baseline (OOM on 100K) |
| Standard checkpointing (Ch6-02) | 90% | 90% | 가능하지만 느림 |
| **Selective (Megatron)** | **80%** | **5%** | ⭐ 최적 |
| Flash Attention | 10-30% | -10% | 보조 기법 |

**조합**: Selective + Flash Attention = **100K+ token training** 가능.

---

## 🤔 생각해볼 문제

**문제 1** (기초): Attention score matrix 를 "recompute" 한다는 것이 정확히 무엇을 의미하는가? Q·K^T 를 다시 계산하는가, 아니면 softmax 를 다시 계산하는가? 각각의 cost 를 비교하라.

<details>
<summary>해설</summary>

**Attention score 재계산 = $Q \cdot K^T$ 재계산** (대부분의 cost).

- Forward: $Q, K, V$ 보유 → $(Q \cdot K^T) \in \mathbb{R}^{b \times n_h \times s \times s}$ compute
- Backward: $(Q, K)$ 로부터 $\frac{\partial L}{\partial Q}, \frac{\partial L}{\partial K}$ 계산 필요 → $(Q \cdot K^T)$ 필요
- Softmax: 이미 저장되므로 재계산 불필요 (또는 매우 저렴)

**Cost**: $O(b \cdot n_h \cdot s^2 \cdot h/n_h) = O(bs^2 h)$ FLOP ← 상당함.

따라서 Selective recomputation 에서 attention score 는 **저장** 선택 (Ch6-01 의 full save 와는 다름).

</details>

**문제 2** (심화): LayerNorm output $\mu, \sigma$ (mean, variance) 를 "저장" 해야 하는가, 아니면 backward 에서 다시 계산 가능한가?

<details>
<summary>해설</summary>

**문제**: LayerNorm backward 에서 $\frac{\partial L}{\partial x}$ 계산하려면:
$$
\frac{\partial L}{\partial x} = \frac{\partial L}{\partial y} \times \frac{\partial y}{\partial \mu} + \frac{\partial \mu}{\partial x}
$$

$\mu, \sigma$ 가 필요.

**선택**:
1. **저장**: $\mu, \sigma$ 명시적 저장 (tiny: $b \times s$ 값만) → 재계산 cost 불필요
2. **재계산**: $x$ 로부터 $\mu, \sigma$ 다시 계산 (element-wise sum/mean = 저렴)

실제로는 **저장 비용이 미미** 하므로 저장하는 것이 일반적. Selective recomputation 의 "재계산 대상" 은 주로 **activation function** (ReLU, GELU) 과 **dropout mask** 선택.

</details>

**問題 3** (論文 批評): Korthikanti et al. (2022) 은 selective recomputation 으로 "대규모 모델 에서는 activation 이 병목" 이라고 주장한다. 그러나 modern hardware (H100 with NVLink) 에서는 memory bandwidth 가 극도로 높아졌다. 이 경우 selective 이 여전히 필요한가?

<details>
<summary>해설</summary>

**High-bandwidth hardware 의 영향**:
- A100: 2TB/s, H100: 4.8TB/s (PCIe 버전) / 7.4TB/s (NVLink)
- 활성화: 저장/로드 시간 감소

**그래도 selective 이 필요한 이유**:
1. **Activation size 문제는 time 이 아니라 space** — bandwidth 높아도 GPU 메모리 용량은 고정 (80GB A100, H100)
2. **100K token 에서 attention 은 여전히 병목** — $bs^2 = 1 \times 100K^2 = 10B$ elements = 40GB
3. **다른 layer 의 activation 도 누적** — memory 용량 제약은 bandwidth 로 극복 불가

**결론**: Bandwidth 가 높을수록 **compute overhead 최소화** 가 더 중요 (5% overhead on fast compute) → selective recomputation 의 가치 증가.

</details>

---

<div align="center">

[◀ 이전: 02. Gradient Checkpointing](./02-gradient-checkpointing.md) | [📚 README](../README.md) | [다음: 04. Sequence Parallelism ▶](./04-sequence-parallelism.md)

</div>
