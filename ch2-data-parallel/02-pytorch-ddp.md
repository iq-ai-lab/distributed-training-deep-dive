# 02. PyTorch DistributedDataParallel (DDP)

## 🎯 핵심 질문

- `torch.distributed.init_process_group()` 가 정확히 무엇을 초기화하는가? (rank, world_size, backend)
- PyTorch 의 `DistributedDataParallel` 은 내부적으로 어떻게 gradient AllReduce 를 구현하는가?
- NCCL, Gloo, MPI 세 backend 중 언제 어느 것을 선택해야 하는가?
- `DistributedSampler` 가 왜 필요한가? (deterministic sharding + epoch 기반 reshuffle)
- `torch.nn.parallel.DistributedDataParallel` 과 `torch.nn.DataParallel` 의 근본적 차이는?

---

## 🔍 왜 이 PyTorch API 가 중요한가

이 문서는 "DDP 가 모든 GPU 를 자동으로 동기화한다" 는 추상적 이해를 **구체적 API 레벨의 이해** 로 전환합니다. 대부분의 분산 학습은 PyTorch 의 DDP 로 구현되므로, 다음을 정확히 알아야 합니다:

1. **Process Group 의 개념** — rank 와 world_size 의 의미
2. **Backend 선택의 실전 기준** — NCCL (GPU), Gloo (flexibility), MPI (legacy)
3. **Communication Primitive** — AllReduce, AllGather, ReduceScatter 의 wrapping
4. **DistributedSampler 의 필수성** — 각 rank 가 다른 배치를 get 해야 함

---

## 📐 수학적 선행 조건

- **Ch2-01. Data Parallelism 의 기본** — gradient averaging 의 수학
- **PyTorch Autograd** — backward graph, `torch.autograd.grad()`
- **Collective Communication (Ch1)** — AllReduce, AllGather 개념
- (선택) Linux process / MPI 기초

---

## 📖 직관적 이해

### Process Group 의 개념

```
Machine 1                   Machine 2
┌──────────┐               ┌──────────┐
│ GPU 0    │               │ GPU 2    │
│ rank=0   │◄─────────────►│ rank=2   │
│world_size=4              world_size=4
└──────────┘               └──────────┘
│ GPU 1    │               │ GPU 3    │
│ rank=1   │◄─────────────►│ rank=3   │
└──────────┘               └──────────┘
     ▲                          ▲
     └──────────────────────────┘
     NCCL (intra-node: NVLink)
     NCCL (inter-node: InfiniBand)
```

### Flow: Launch → Init → Forward/Backward → AllReduce

```
torchrun --nproc_per_node=4 train.py
          │
          ├─► spawn 4 processes (rank=0,1,2,3)
          │
          ├─► each process:
          │     torch.distributed.init_process_group()
          │     ├─ rank: process 고유 ID
          │     ├─ world_size: 총 process 수
          │     ├─ backend: 'nccl' (GPU) or 'gloo'
          │     └─ init_method: 'env://' (shared file) 또는 'tcp://'
          │
          ├─► model = DistributedDataParallel(model)
          │     ├─ 모든 rank 가 동일 model 복사
          │     └─ register AllReduce hook on backward
          │
          └─► training loop:
                for batch in sampler (DistributedSampler):
                  forward
                  loss.backward()
                    ├─ local gradient 계산
                    └─ hook triggered → AllReduce on each param
                  optimizer.step()
```

---

## ✏️ 엄밀한 정의

### 정의 2.4 — Process Group

**Process Group** — distributed training 에서 communication 참여 프로세스들의 집합:

$$\mathcal{G} = \{P_0, P_1, \ldots, P_{N-1}\}$$

각 process $P_k$ 는:
- **Rank** $r \in \{0, 1, \ldots, N-1\}$ — 그룹 내 고유 ID
- **World size** $N$ — 그룹의 총 크기
- **Backend** $B \in \{\text{NCCL}, \text{Gloo}, \text{MPI}\}$ — communication 구현

### 정의 2.5 — Distributed Data Sampler

**DistributedSampler** — rank 마다 다른 subset 을 제공하는 sampler:

$$\mathcal{B}_k = \{i : i \bmod N = k\} \cap \text{shuffled indices}$$

Epoch $e$ 마다 deterministic reshuffle (동일 seed + epoch offset):

$$\text{seed}_e = \text{base\_seed} + e$$

### 정의 2.6 — DDP 의 AllReduce Hook

**Backward 시 자동 trigger**:

각 parameter $p$ 의 gradient 가 계산되면:
$$g_p^{(k)} \xrightarrow{\text{AllReduce}} \bar{g}_p = \frac{1}{N}\sum_{j=0}^{N-1} g_p^{(j)}$$

PyTorch 는 layer-reverse 순서로 bucket 을 구성하여 overlap 최대화 (Ch2-03).

---

## 🔬 정리와 증명

### 정리 2.4 (DDP 의 Gradient Synchronization)

**정리**. `torch.nn.parallel.DistributedDataParallel(model, device_ids=[rank])` 를 사용하면, backward pass 중에 각 layer 의 gradient 가 자동으로 AllReduce 되고, 업데이트는 모든 rank 에서 동일하게 진행된다.

**증명 sketch**:
- DDP 는 모든 parameter 에 `register_post_backward_hook()` 설정
- Gradient 계산 직후 hook 실행 → `torch.distributed.all_reduce(grad)`
- AllReduce 결과를 gradient 에 저장 (divided by world_size 포함)
- Optimizer step: 모든 rank 가 동일 gradient 를 본다 → 동일 업데이트 $\square$

### 정리 2.5 (DistributedSampler 의 Determinism)

**정리**. 모든 rank 에서 동일한 base seed 와 epoch 를 사용하면, DistributedSampler 는 epoch 마다 동일하게 shuffled 되지만 각 rank 마다 다른 subset 을 제공한다.

**증명**: Sampler 의 seed 는 `torch.manual_seed(base_seed + epoch)` 로 설정되므로, 모든 rank 에서 동일한 random permutation 을 생성 → 각 rank 는 `indices[rank::world_size]` subset 을 independent 하게 get. $\square$

### 정리 2.6 (Backend 선택의 통신 시간)

| Backend | Intra-Node | Inter-Node | 용도 |
|---------|-----------|-----------|------|
| **NCCL** | GPU-to-GPU (NVLink 600 GB/s) | GPU-to-GPU (InfiniBand 200 Gbps) | GPU 분산 학습 (권장) |
| **Gloo** | CPU mediation (PCIe 64 GB/s) | Ethernet (1-25 Gbps) | CPU / debugging |
| **MPI** | Implementation-dependent | Requires external MPI | Legacy (Horovod 등) |

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — Single Machine, Multi-GPU 초기화

```python
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import os

def setup(rank, world_size):
    """각 rank 에서 호출되는 초기화"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    dist.init_process_group(
        backend='nccl',  # GPU 용
        init_method='env://',
        rank=rank,
        world_size=world_size
    )

def cleanup():
    dist.destroy_process_group()

def train_one_epoch(rank, world_size):
    setup(rank, world_size)
    
    # 모델 생성
    model = nn.Linear(10, 1)
    model = nn.parallel.DistributedDataParallel(
        model.to(rank),
        device_ids=[rank]
    )
    
    # Dummy data
    X = torch.randn(32, 10).to(rank)
    y = torch.randn(32, 1).to(rank)
    
    # Forward + Backward
    output = model(X)
    loss = nn.MSELoss()(output, y)
    loss.backward()
    
    # 모든 rank 에서 gradient 가 동일한지 확인
    for param in model.parameters():
        if param.grad is not None:
            dist.all_reduce(param.grad, op=dist.ReduceOp.SUM)
            param.grad /= world_size
            print(f"Rank {rank}: grad norm = {param.grad.norm().item():.6f}")
    
    cleanup()

# Multi-GPU launch
# mp.spawn(train_one_epoch, args=(2,), nprocs=2)
print("Example: mp.spawn(train_one_epoch, args=(2,), nprocs=2)")
```

### 실험 2 — DistributedSampler 동작 검증

```python
import torch
from torch.utils.data import Dataset, DataLoader
from torch.utils.data.distributed import DistributedSampler

class DummyDataset(Dataset):
    def __init__(self, size=100):
        self.size = size
    
    def __len__(self):
        return self.size
    
    def __getitem__(self, idx):
        return torch.randn(10), torch.randn(1)

# Simulated: world_size=2, rank=0
world_size = 2
rank = 0
dataset = DummyDataset(size=100)

# 동일 seed 로 초기화
base_seed = 42
sampler = DistributedSampler(
    dataset,
    num_replicas=world_size,
    rank=rank,
    shuffle=True,
    seed=base_seed
)

# Epoch 0
sampler.set_epoch(0)
indices_epoch0 = list(sampler)
print(f"Rank {rank}, Epoch 0, Indices (first 10): {indices_epoch0[:10]}")
print(f"Total samples for rank {rank}: {len(indices_epoch0)}")

# Epoch 1 (different shuffle)
sampler.set_epoch(1)
indices_epoch1 = list(sampler)
print(f"Rank {rank}, Epoch 1, Indices (first 10): {indices_epoch1[:10]}")

# rank=1 과 비교 (시뮬레이션)
rank = 1
sampler_rank1 = DistributedSampler(
    dataset,
    num_replicas=world_size,
    rank=rank,
    shuffle=True,
    seed=base_seed
)
sampler_rank1.set_epoch(0)
indices_rank1_epoch0 = list(sampler_rank1)
print(f"\nRank {rank}, Epoch 0, Indices (first 10): {indices_rank1_epoch0[:10]}")

# 검증: rank 0 과 rank 1 의 인덱스가 다른지 확인
print(f"\nAre rank 0 and rank 1 indices disjoint? {len(set(indices_epoch0) & set(indices_rank1_epoch0)) == 0}")
```

### 실험 3 — Gradient AllReduce 수동 vs DDP

```python
import torch
import torch.nn as nn

def manual_allreduce_simulation():
    """N=2 rank 에서 manual AllReduce"""
    torch.manual_seed(42)
    
    # 2 개 rank 시뮬레이션
    N = 2
    model = nn.Linear(10, 1)
    initial_weight = model.weight.data.clone()
    
    X_full = torch.randn(16, 10)
    y_full = torch.randn(16, 1)
    
    # Rank-wise gradient
    grads = []
    for rank in range(N):
        model.weight.data = initial_weight.clone()
        X_local = X_full[rank*8:(rank+1)*8]
        y_local = y_full[rank*8:(rank+1)*8]
        
        output = model(X_local)
        loss = nn.MSELoss()(output, y_local)
        loss.backward()
        grads.append(model.weight.grad.clone())
    
    # Manual AllReduce
    grad_allreduced = torch.stack(grads).sum(dim=0) / N
    
    return grad_allreduced

def ddp_simulation():
    """DDP 의 AllReduce (simulated)"""
    torch.manual_seed(42)
    
    model = nn.Linear(10, 1)
    X_full = torch.randn(16, 10)
    y_full = torch.randn(16, 1)
    
    # DDP 는 배치 16 을 2 개 rank 로 분할 (각 8)
    output = model(X_full)
    loss = nn.MSELoss()(output, y_full)
    loss.backward()
    
    # DDP 는 내부적으로 gradient 를 AllReduce 하고 world_size 로 나눔
    ddp_grad = model.weight.grad.clone() / 2
    
    return ddp_grad

# 비교
manual_grad = manual_allreduce_simulation()
ddp_grad = ddp_simulation()

print("Manual AllReduce gradient: {:.6f}".format(manual_grad.norm().item()))
print("DDP gradient (simulated): {:.6f}".format(ddp_grad.norm().item()))
print("Should be equal: {:.2e}".format((manual_grad - ddp_grad).norm().item()))
```

### 실험 4 — Backend 성능 비교 (Local)

```python
import torch
import torch.distributed as dist
import time
import os

def benchmark_allreduce(backend, world_size=2):
    """Backend 별 AllReduce latency (local machine)"""
    os.environ['MASTER_ADDR'] = 'localhost'
    os.environ['MASTER_PORT'] = '12355'
    
    # Note: 실제 multi-GPU 실행 필요
    # 여기서는 pseudo code
    print(f"Benchmarking {backend} with world_size={world_size}")
    
    tensor_sizes = [1024, 1024**2, 1024**3]  # 1KB, 1MB, 1GB
    
    for size in tensor_sizes:
        tensor = torch.randn(size)
        
        # Warmup
        for _ in range(5):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        
        # Benchmark
        start = time.time()
        for _ in range(20):
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
        elapsed = time.time() - start
        
        throughput = size * 20 / elapsed / 1e9  # GB/s
        print(f"  Size {size:>10}: {throughput:>6.2f} GB/s")

# 실제 실행은 distributed environment 필요
print("Backend 성능 벤치마크는 실제 multi-GPU 환경에서 실행 필요")
```

---

## 🔗 실전 활용

### 1. Typical Training Loop with DDP

```python
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

def main(rank, world_size):
    # Setup
    dist.init_process_group(
        backend='nccl',
        init_method='env://',
        rank=rank,
        world_size=world_size
    )
    
    # Model
    model = nn.Linear(10, 1)
    model = nn.parallel.DistributedDataParallel(model.to(rank), device_ids=[rank])
    
    # Data
    dataset = DummyDataset(100)
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True)
    loader = DataLoader(dataset, batch_size=32, sampler=sampler)
    
    # Optimizer
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    
    # Training
    model.train()
    for epoch in range(10):
        sampler.set_epoch(epoch)
        for X, y in loader:
            X, y = X.to(rank), y.to(rank)
            
            output = model(X)
            loss = nn.MSELoss()(output, y)
            
            optimizer.zero_grad()
            loss.backward()  # AllReduce happens here
            optimizer.step()
    
    dist.destroy_process_group()

# Launch via: torchrun --nproc_per_node=4 script.py
```

### 2. Backend 선택 가이드

- **NCCL (GPU)**: 가장 빠름, NVLink 지원, multi-node 권장
- **Gloo (CPU/Mixed)**: 디버깅, CPU 학습, smaller batches
- **MPI (Legacy)**: Horovod 등 특수 환경

### 3. 모니터링 및 디버깅

```python
# NCCL_DEBUG=INFO 로 ring formation 확인
os.environ['NCCL_DEBUG'] = 'INFO'

# Rank 0 만 logging
if rank == 0:
    print(f"World size: {world_size}")
    print("Training started...")
```

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| NCCL 가 설치되어 있음 | PyTorch CUDA 버전 일치 필요 |
| 모든 rank 에서 동일 PyTorch 버전 | Version mismatch → pickle error |
| ProcessGroup 생성 후 모든 rank 이 동기화됨 | Rank 0 failure → deadlock (timeout 필요) |
| DistributedSampler 의 deterministic seed | Custom sampler 는 직접 구현 필요 |
| AllReduce 는 blocking | Non-blocking AllReduce 는 advanced (Ch2-03) |

---

## 📌 핵심 정리

$$\boxed{\text{DDP} \equiv \text{Sync Gradient AllReduce} + \text{Layer-Reverse Bucket} + \text{NCCL Overlap}}$$

| 요소 | 역할 |
|------|------|
| **rank, world_size** | Process group 내 process 식별 |
| **Backend** | NCCL (GPU) / Gloo (CPU) / MPI (legacy) |
| **AllReduce Hook** | Backward 중에 자동 trigger |
| **DistributedSampler** | 각 rank 마다 다른 배치 subset 제공 |
| **Bucket** | Layer-reverse 순서로 gradient 모아서 overlap 최대화 |

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

`torch.distributed.init_process_group(backend='nccl', rank=0, world_size=4)` 와 `rank=1, world_size=4` 의 차이는 무엇인가?

<details><summary>해설</summary>

**답**: rank 는 process 그룹 내 고유 ID 지정.
- rank=0: 모든 rank 로 broadcast 할 때 source
- rank=1,2,3: consumer

AllReduce 는 모두 동등하지만, broadcast/scatter 등에서 source rank 가 중요.

</details>

### 문제 2 (심화)

DistributedSampler 에서 `set_epoch(epoch)` 를 호출하지 않으면 어떻게 되는가? (Hint: seed 가 변하지 않음)

<details><summary>해설</summary>

**답**: 매 epoch 마다 동일한 shuffle 이 반복됨 (deterministic 하지만 data leakage 가능).

**대응**: 반드시 training loop 에서 `sampler.set_epoch(epoch)` 호출.

</details>

### 문제 3 (논문 비평)

PyTorch 1.5 이전에는 DataParallel 만 있었는데 (single-machine, only CPU gradient reduction), 왜 DDP 로 전환했는가?

<details><summary>해설</summary>

**답**: DataParallel 은:
- 각 GPU 의 배치를 CPU 로 모아 gradient 계산 → inefficient
- Multi-node 불가능

DDP:
- NCCL 로 GPU-to-GPU AllReduce (NVLink 활용)
- Multi-node 지원
- Gradient bucketing 으로 overlap 가능

→ 10배 이상 빠름

</details>

---

<div align="center">

[◀ 이전: 01. Data Parallelism 의 기본](./01-data-parallelism-basics.md) | [📚 README](../README.md) | [다음: 03. Gradient Bucket 과 Overlap ▶](./03-gradient-bucket-overlap.md)

</div>
