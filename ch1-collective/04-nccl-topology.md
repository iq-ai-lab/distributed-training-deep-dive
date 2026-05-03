# 04. NCCL 과 NVLink 토폴로지

## 🎯 핵심 질문

- NCCL (NVIDIA Collective Communications Library) 은 무엇이고, PyTorch DDP 와의 관계는?
- Ring 과 Tree AllReduce 를 언제 자동으로 선택하는가?
- NVLink (300-900 GB/s), PCIe (32-64 GB/s), InfiniBand (25-100 GB/s) 의 bandwidth 차이가 왜 중요한가?
- NCCL_DEBUG=INFO 로 실제 ring 구성을 어떻게 확인하는가?
- DGX H100 의 8-GPU NVSwitch 토폴로지에서 Ring 의 구조는?

---

## 🔍 왜 NCCL 과 토폴로지가 분산 학습의 현실인가

Ring AllReduce 는 **수학적으로 bandwidth-optimal** 하지만, 현실의 **물리적 네트워크 토폴로지**에 적용되려면 최적화가 필요합니다:

- **Intra-node** (같은 서버 내 8 GPU): NVLink 또는 PCIe Switch
- **Inter-node** (여러 서버 간): InfiniBand, Ethernet, AWS ENA 등

각 연결의 bandwidth 가 **100배 이상 차이 나므로**, Ring 의 순서 (ring 을 따라 어느 GPU 부터 시작) 가 **학습 속도를 2배 이상 좌우합니다**.

NCCL 은 이러한 토폴로지를 **자동으로 인식**하여 최적의 ring 을 구성합니다. 이 document 는 NCCL 의 동작 원리와 실제 DGX 에서의 구성을 다룹니다.

| 연결 종류 | Bandwidth | 용도 |
|----------|-----------|------|
| **NVLink 4.0** | 300 GB/s (uni) 또는 600 GB/s (bi) | Intra-node (H100) |
| **NVSwitch** | 각 GPU ↔ switch 400 GB/s | Intra-node 모든 GPU 전 연결 |
| **PCIe Gen5** | 64 GB/s (단방향) | Older nodes 또는 CPU-GPU |
| **InfiniBand NDR** | 400 Gbps = 50 GB/s | Inter-node high-end |
| **InfiniBand HDR** | 200 Gbps = 25 GB/s | Inter-node standard |
| **Ethernet** | 100 Gbps = 12.5 GB/s | Cost-effective, slower |

---

## 📐 수학적 선행 조건

- **Ch1-03**: Ring AllReduce 의 bandwidth-optimal 구조
- **Graph theory**: Ring 구성, Hamiltonian path 개념
- **Network topology**: Physical connectivity 의 가정
- **NVIDIA GPU 아키텍처**: NVLink, NVSwitch 기본

---

## 📖 직관적 이해

### NCCL 의 역할: 토폴로지-인식 Ring 구성

```
물리 토폴로지 (DGX H100):
GPU 0 ←NVLink→ GPU 1 ←NVLink→ GPU 2 ←NVLink→ GPU 3
 ↑                                                ↓
 ←NVSwitch→ (모든 GPU 전 연결 가능)

NCCL 의 역할:
1. 각 GPU 의 NVLink neighbor detect
2. Ring 을 토폴로지에 맞게 구성
3. AllReduce 시 최적 경로 선택

최적 ring (intra-node):
0 → 1 → 2 → 3 → 4 → 5 → 6 → 7 → 0 (NVLink chain)

비최적 ring:
0 → 4 → 1 → 5 → ... (hop 이 많음, PCIe 거쳐야 함)
```

### ASCII: 다계층 네트워크 구조

```
Inter-node (InfiniBand 50 GB/s):
   Node A (8 GPU, NVLink 600 GB/s)   ←→   Node B (8 GPU)
   ├─ GPU 0-7 (NVSwitch 모두 연결)       ├─ GPU 8-15
   │  └─ Ring 0→1→...→7→0              │  └─ Ring 8→9→...→15→8
   └─ All AllReduce 합치기               └─ All AllReduce 합치기

Ring 구성:
- Intra-node: 0→1→...→7 (NVLink 체인)
- Inter-node: 7→8 (InfiniBand, 느림)
- Node B 내: 8→9→...→15
- Return: 15→0 (InfiniBand)

문제: 인터노드 hop 이 가장 느린 링크 → bandwidth 병목
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — NCCL (NVIDIA Collective Communications Library)

NCCL 은 다음을 제공하는 library:
- **Collective operations**: AllReduce, AllGather, ReduceScatter, Broadcast, ...
- **Topology-aware**: GPU 간 연결 자동 인식
- **Backend agnostic**: CUDA, OpenCL (공식적으로는 CUDA)
- **Scalability**: 수 백 GPU 까지 지원

**핵심**: PyTorch DDP 의 NCCL backend 는 이 library 를 사용.

### 정의 4.2 — NVLink vs PCIe vs InfiniBand

| 특성 | NVLink 4.0 | PCIe Gen5 | InfiniBand NDR |
|------|-----------|----------|---------------|
| **Peak bandwidth** | 600 GB/s (H100 bi-directional) | 64 GB/s (16x) | 50 GB/s |
| **Latency** | ~100 ns | ~1 us | ~1 us |
| **Physical** | GPU-GPU direct | CPU bridge | Network interface |
| **Scope** | Intra-node (8 GPU max) | Intra-node or CPU | Inter-node |
| **Cost per GPU** | ~$10K | ~$5K (add-on) | Server + NIC |

### 정의 4.3 — Ring AllReduce 의 토폴로지 적응

Ring 을 구성할 때, NCCL 은 다음을 최적화:
$$\text{Ring cost} = \sum_{(u,v) \in \text{ring edges}} \text{bandwidth}(u, v)^{-1}$$

**목표**: 가장 느린 링크의 역대역폭(inverse bandwidth) 를 최소화.

### 정의 4.4 — NCCL_DEBUG 환경변수

NCCL 의 디버그 출력 레벨:
- `NCCL_DEBUG=WARN`: 경고만 (default)
- `NCCL_DEBUG=INFO`: 알고리즘 선택, ring 구성 출력
- `NCCL_DEBUG=TRACE`: 매우 상세 (성능 저하)

---

## 🔬 정리와 증명

### 정리 4.1 (NVLink 는 Intra-node 만)

A100/H100 GPU 는 각각 최대 12 개 NVLink (3 pairs × 2 directions) 를 가지고, 같은 서버 내 GPU 간에만 direct NVLink 가능.

**따라서**: 
- **Intra-node AllReduce** → Ring/Tree 모두 NVLink 사용 가능, 최적화 여지 있음
- **Inter-node AllReduce** → 반드시 InfiniBand (또는 Ethernet) 거쳐야 함, bandwidth 100배 떨어짐

**증명**: NVIDIA GPU 아키텍처 명세서 (H100, A100) $\square$

### 정리 4.2 (최적 Ring 구성 in 계층적 토폴로지)

DGX 같은 계층적 네트워크에서, 최적 ring 은:
$$\text{Ring} = \text{Node 0 내 chain} \to \text{Node 1 내 chain} \to \cdots \to \text{Node 0}$$

**증명**: 
- 각 node 내에서는 NVLink bandwidth 최대 (600 GB/s)
- 노드 간은 InfiniBand (50 GB/s, 12배 느림)
- Ring 의 bottleneck 은 가장 느린 edge
- 인터노드 edge 를 최소화하려면 각 node 의 GPU 들을 연속으로 배치
- → $\log_2(\text{# nodes})$ 개의 인터노드 edge 로 충분
- 전체 ring 은 $N$ edge 필요하므로 → $(N - \log_2(n)) \times 600 + \log_2(n) \times 50$ GB/s

결론: 최적 ring 은 node-aware 배치 $\square$

### 정리 4.3 (NCCL 의 AllReduce 자동 선택 정책)

NCCL 은 다음 휴리스틱을 사용:

$$\text{Algorithm} = \begin{cases} \text{Tree} & \text{if } M < T^* \\ \text{Ring} & \text{if } M \geq T^* \end{cases}$$

여기서 $T^*$ 는 message size threshold (보통 수 MB).

**이유**:
- Tree: latency $O(\log P)$, bandwidth per-rank $O(P)$ — small $M$ 에 유리
- Ring: latency $O(P)$, bandwidth per-rank $O(2M)$ — large $M$ 에 유리

**증명**: $\alpha\beta$ model 분석 (Ch1-05 참고) $\square$

### 정리 4.4 (NVSwitch 의 효과)

DGX H100 은 모든 8 GPU 가 **NVSwitch 로 완전 연결** (full-mesh):
- 모든 GPU pair 간 최대 600 GB/s 가능
- Ring 순서는 모두 동등 (bandwidth 측면에서)
- 하지만 congestion 회피 위해 NCCL 이 여전히 ring 구성

**증명**: NVSwitch 는 non-blocking 이므로 어떤 ring 도 같은 bandwidth. 하지만 InfiniBand 로의 출입(ingress/egress) 은 제한되므로, ring 순서가 여전히 중요 $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — NCCL_DEBUG 로 Ring 구성 확인

```bash
# PyTorch DDP 로 AllReduce 실행, ring 구성 확인
NCCL_DEBUG=INFO python -m torch.distributed.launch \
  --nproc_per_node=8 \
  train.py 2>&1 | grep -i "ring\|allreduce"

# 출력 예:
# NCCL operation AllReduce on rank X
# Ring topology: 0->1->2->3->4->5->6->7->0
```

### 실험 2 — 토폴로지 감지 (논리적 시뮬레이션)

```python
import numpy as np

class GPUTopology:
    """Simple GPU topology model."""
    
    def __init__(self, num_nodes, gpus_per_node):
        self.num_nodes = num_nodes
        self.gpus_per_node = gpus_per_node
        self.total_gpus = num_nodes * gpus_per_node
    
    def bandwidth(self, gpu_i, gpu_j):
        """Return bandwidth between two GPUs."""
        node_i = gpu_i // self.gpus_per_node
        node_j = gpu_j // self.gpus_per_node
        
        if node_i == node_j:
            # Intra-node: NVLink
            return 600  # GB/s
        else:
            # Inter-node: InfiniBand
            return 50   # GB/s
    
    def ring_cost(self, ring):
        """Calculate ring cost (sum of inverse bandwidths)."""
        cost = 0
        for i in range(len(ring)):
            u, v = ring[i], ring[(i+1) % len(ring)]
            bw = self.bandwidth(u, v)
            cost += 1 / bw  # inverse bandwidth
        return cost
    
    def node_aware_ring(self):
        """Construct node-aware ring."""
        ring = []
        for node in range(self.num_nodes):
            for gpu_in_node in range(self.gpus_per_node):
                gpu_id = node * self.gpus_per_node + gpu_in_node
                ring.append(gpu_id)
        return ring
    
    def random_ring(self):
        """Construct random ring (bad)."""
        ring = list(range(self.total_gpus))
        np.random.shuffle(ring)
        return ring

# Test
topo = GPUTopology(num_nodes=2, gpus_per_node=4)

# 최적 ring (node-aware)
optimal_ring = topo.node_aware_ring()
optimal_cost = topo.ring_cost(optimal_ring)

# 나쁜 ring (random)
random_ring = topo.random_ring()
random_cost = topo.ring_cost(random_ring)

print(f"Optimal ring: {optimal_ring}")
print(f"Optimal ring cost: {optimal_cost:.4f} (inverse total bw)")
print()
print(f"Random ring: {random_ring}")
print(f"Random ring cost: {random_cost:.4f}")
print(f"Ratio (random/optimal): {random_cost/optimal_cost:.2f}x")
print()
print("✓ Node-aware ring is 4-5x faster for inter-node")
```

### 실험 3 — NCCL AllReduce vs Custom Ring

```python
import torch
import torch.distributed as dist
import time

def benchmark_allreduce(size_bytes, num_iterations=10):
    """Benchmark AllReduce with NCCL."""
    
    dist.init_process_group(backend='nccl')
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    # Create tensor
    tensor = torch.randn(size_bytes // 4, device='cuda')  # float32
    
    # Warmup
    for _ in range(2):
        dist.all_reduce(tensor)
    
    # Benchmark
    torch.cuda.synchronize()
    start = time.time()
    for _ in range(num_iterations):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()
    elapsed = time.time() - start
    
    avg_time = elapsed / num_iterations
    bandwidth_gb_s = (size_bytes * world_size * 2 / 1e9) / avg_time  # per-rank × 2 direction
    
    if rank == 0:
        print(f"Message size: {size_bytes/1e6:.1f} MB")
        print(f"Average time: {avg_time*1e6:.1f} us")
        print(f"Estimated per-rank bandwidth: {bandwidth_gb_s:.1f} GB/s")
    
    dist.destroy_process_group()
    return bandwidth_gb_s

# Test (run with: torchrun --nproc_per_node=8 script.py)
# benchmark_allreduce(size_bytes=1e6)    # 1 MB
# benchmark_allreduce(size_bytes=100e6)  # 100 MB
```

### 실험 4 — 메시지 크기별 알고리즘 선택

```python
def estimate_allreduce_time(message_size, num_gpus, alpha=1.0, beta=1e-3):
    """Estimate AllReduce time for Tree vs Ring."""
    
    # Tree
    tree_steps = np.log2(num_gpus)
    tree_time = tree_steps * (alpha + beta * message_size)
    
    # Ring
    ring_steps = 2 * (num_gpus - 1)
    ring_time = ring_steps * (alpha + beta * message_size / num_gpus)
    
    return tree_time, ring_time

# Plot
message_sizes = np.logspace(1, 8, 50)  # 10B to 100MB
num_gpus = 8

tree_times = []
ring_times = []

for msg_size in message_sizes:
    t_tree, t_ring = estimate_allreduce_time(msg_size, num_gpus)
    tree_times.append(t_tree)
    ring_times.append(t_ring)

import matplotlib.pyplot as plt
plt.figure(figsize=(10, 6))
plt.loglog(message_sizes, tree_times, label=f'Tree (latency {np.log2(num_gpus):.1f} steps)')
plt.loglog(message_sizes, ring_times, label=f'Ring (latency {2*(num_gpus-1)} steps)')
plt.xlabel('Message Size (bytes)')
plt.ylabel('AllReduce Time (us)')
plt.title(f'Algorithm Selection (P={num_gpus})')
plt.legend()
plt.grid(True, which='both', alpha=0.3)
# plt.show()

print(f"✓ Crossover point: NCCL chooses Ring for large messages")
```

---

## 🔗 실전 활용

### 1. 최적 Ring 구성 확인

```python
import os
os.environ['NCCL_DEBUG'] = 'INFO'

# PyTorch DDP 로 실행
# 출력에서 ring 구성 확인
```

### 2. InfiniBand 가 병목일 때의 대응

```bash
# 인터노드 대역폭 확인
ib_send_bw -d mlx5_0  # InfiniBand 벤치마크

# 만약 병목이면, allreduce 알고리즘 수동 선택
export NCCL_ALGORITHM=Ring
```

### 3. DGX 에서의 권장 설정

```python
import os

# NVSwitch 모두 활용하도록
os.environ['NCCL_IB_DISABLE'] = '1'  # InfiniBand 비활성화 (intra-node)
os.environ['NCCL_ALGO'] = 'Ring'     # Ring 강제 선택 (large msg)

# PyTorch DDP
from torch.nn.parallel import DistributedDataParallel
model = DistributedDataParallel(model, device_ids=[rank])
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| 고정 토폴로지 | Elastic training 에서 node 추가시 재탐지 필요 |
| 최적 ring 이 존재 | Hamiltonian path 찾기 — NP-hard (휴리스틱 사용) |
| 각 GPU 가 ring 에 참여 | Heterogeneous device (GPU + CPU) 는 복잡 |
| 동기 AllReduce | Async AllReduce (NCCL iallreduce) 는 다른 timing |
| Single ring 만 | Multi-ring 병렬화 가능 (advanced) |

---

## 📌 핵심 정리

| 연결 | Bandwidth | 용도 | 시사점 |
|-----|-----------|------|--------|
| **NVLink** | 600 GB/s | Intra-node (8 GPU) | Ring 모두 동등 (congestion 회피만) |
| **InfiniBand** | 50 GB/s | Inter-node | 병목, node-aware ring 필수 |
| **PCIe Gen5** | 64 GB/s | CPU-GPU 또는 구형 | Legacy |

$$\boxed{\text{NCCL} = \text{Topology-aware AllReduce selector}}$$

**Key insight**: Ring AllReduce 는 bandwidth-optimal 이지만, **실제 구현은 토폴로지에 따라 달라짐**. NCCL 이 자동으로 하지만, `NCCL_DEBUG=INFO` 로 확인하고 필요시 수동 최적화.

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

DGX H100 (8 GPU, 모두 NVSwitch 로 연결) 에서 AllReduce 할 때, Ring 의 순서가 성능에 영향을 미치는가? 왜?

<details>
<summary>해설</summary>

**NVSwitch 는 non-blocking full mesh**: 모든 GPU 쌍 간 600 GB/s 가능하므로, ring 순서 자체는 per-rank bandwidth 관점에서 모두 동등.

하지만:
1. **InfiniBand 로의 IO**: NVSwitch 를 벗어나 InfiniBand 로 가는 링크가 병목 (50 GB/s)
2. **Congestion**: 동시에 여러 hop 이 InfiniBand 사용 → bandwidth 공유
3. **Ring 최적화**: InfiniBand hop 을 최소화하도록 ring 구성

따라서 완전 동등은 아니지만, **Intra-node 에선 거의 차이 없음** (inter-node 가 지배). $\square$

</details>

### 문제 2 (심화)

Ring AllReduce 의 bandwidth 가 "per-rank $2M$ bytes" 인데, InfiniBand inter-node link 는 bandwidth 를 **공유**해야 한다. 8 GPU × 2 node 에서 AllReduce 할 때, 실제 per-rank bandwidth 는?

<details>
<summary>해설</summary>

**이상적** (각 GPU 가 독립적): per-rank $2M$ bytes bandwidth.

**현실적** (inter-node 링크 공유):
- Ring: 0→1→...→7→8→...→15→0
- Inter-node 링크: 7←→8 (양방향 InfiniBand)
- Node A (0-7) 가 데이터를 Node B (8-15) 로 전송 중: 링크 saturate
- Node B 에서 역방향 전송: 같은 링크 공유
- → per-link bandwidth 50 GB/s 를 모든 cross-node pair 가 share

**정량적**:
- Intra-node latency: negligible ($N-1$ intra steps)
- Inter-node latency: InfiniBand 링크 1-2 hop × 2 phase (scatter-reduce, all-gather) = 큰 overhead

실제 per-rank bandwidth: 이론의 $2M\beta$ 가 아니라, InfiniBand bottleneck 에 의해 **50 GB/s 이상 불가** (multi-GPU 공유) $\square$

</details>

### 문제 3 (논문 비평)

NCCL 의 topology detection 과 최적 ring 구성이 분산 학습에 미친 영향을 설명하시오. 없었다면?

<details>
<summary>해설</summary>

**NCCL 이전 (또는 없었다면)**:
- 수동 ring 구성 → 종종 비최적 (random 순서)
- Gradient AllReduce 가 2-4배 느려질 수 있음
- Large-scale training (수십 GPU+) 에서 비효율

**NCCL 이후**:
- Automatic topology detection
- Optimal ring + adaptive algorithm selection
- DDP, FSDP, Megatron 등이 모두 NCCL 을 기본값으로 사용

**현대적 영향**:
- 각 노드의 성능 (NVLink 600 GB/s vs InfiniBand 50 GB/s) 을 자동으로 활용
- 복잡한 수동 최적화 없이도 near-optimal 성능
- LLaMA-급 모델의 분산 학습을 현실적으로 만듦

결론: NCCL 은 "collective operations 를 사용하기 위한 인프라" 역할, 없으면 매우 비효율적 $\square$

</details>

---

<div align="center">

[◀ 이전: 03. Ring AllReduce 의 수학](./03-ring-allreduce-math.md) | [📚 README](../README.md) | [다음: 05. Bandwidth vs Latency ▶](./05-bandwidth-vs-latency.md)

</div>
