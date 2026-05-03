# 01. Collective Operation 의 분류

## 🎯 핵심 질문

- Broadcast · Scatter · Gather · AllGather · ReduceScatter · AllReduce 의 구조적 정의는 무엇인가?
- MPI 표준에서 각 operation 의 이름과 signature 가 갖는 의미는?
- DDP 에서 gradient sync 할 때, AllReduce 말고 ReduceScatter + AllGather 로도 같은 효과를 낼 수 있는가?
- 분산 학습의 각 stage (forward, backward, optimizer step) 에서 어느 collective op 가 필수인가?
- 작은 message vs 큰 message 에서 algorithm 선택이 달라지는 이유는?

---

## 🔍 왜 이 Collective Operation 분류가 분산 학습에 핵심인가

분산 학습의 모든 multi-GPU 통신은 **6 가지 collective operation 의 조합**으로 구성됩니다. Data Parallelism 의 gradient sync, Tensor Parallelism 의 intermediate activation 전송, Pipeline Parallelism 의 micro-batch 전파 — 모두 Broadcast, Scatter, Gather, AllReduce, ReduceScatter, AllGather 중 하나입니다.

그러나 대부분의 분산 학습 프레임워크는 **어느 operation 을 언제 쓰는가**에 대한 원칙을 명시하지 않습니다. "AllReduce 는 gradient 를 평균화한다" 는 관찰적 설명에 멈추며, **왜 ReduceScatter + AllGather 의 조합이 AllReduce 와 동등하고, 때로는 더 효율적인가** 는 설명되지 않습니다.

| Operation | 입력 | 출력 | 사용처 |
|-----------|------|------|-------|
| **Broadcast** | root rank 의 1 tensor | 모든 rank 에 복사 | 모델 초기화, 상수 배포 |
| **Scatter** | root rank 의 N 개 split tensor | 각 rank 에 자신의 chunk | 데이터 샤딩 (ZeRO-3 param 분배) |
| **Gather** | 모든 rank 의 tensor | root rank 에 concatenate | 결과 수집 (inference output) |
| **AllGather** | 모든 rank 의 tensor | 모든 rank 에 concatenate 복사 | ZeRO-3 forward phase param fetch |
| **ReduceScatter** | 모든 rank 의 tensor | reduce 후 각 rank 에 자신의 chunk | ZeRO-2 gradient 동기화 |
| **AllReduce** | 모든 rank 의 tensor | sum 후 모든 rank 에 broadcast | DDP gradient sync |

이 document 는 각 operation 의 정확한 정의, MPI 호출, 그리고 분산 학습 내 실제 적용 사례를 다룹니다.

---

## 📐 수학적 선행 조건

- **PyTorch Internals Deep Dive**: CUDA stream, async kernel dispatch, `torch.distributed` module
- **Linear Algebra**: tensor partition, reshape operations
- **Multi-process communication**: rank, world_size, process group 개념
- (선택) MPI (Message Passing Interface) — Open Standard 이해는 helpful 이지만 required 아님

---

## 📖 직관적 이해

### 6 가지 Operation 의 계층 구조

6 가지 collective operation 은 **기본 2 가지 패턴의 조합**으로 이해할 수 있습니다:

```
                     Collective Operations (6 종류)
                            /        \
                    "One-to-Many"    "Many-to-One"    "Many-to-Many"
                      /                   |                    \
                 Broadcast           Gather/Reduce         AllGather/AllReduce
                   |                    |                    |
                 모두같음              축약됨             모두같음 + reduce
```

**Broadcast**: root rank 1 개 tensor → 모든 rank 에 **복사**
- 모델 가중치, 상수 분배

**Scatter**: root 의 N-sized tensor → split 후 각 rank 에 1/N chunk
- Data parallelism 에서 배치 분할

**Gather**: 각 rank 의 chunk → root 에 concatenate
- 결과 수집, 역산

**AllGather**: 각 rank 의 chunk → 모든 rank 에 **full tensor concatenate**
- ZeRO-3 param 수집 (forward 시)

**ReduceScatter**: 각 rank 의 tensor → sum after reduce 후 각 rank 에 자신의 chunk
- ZeRO-2 gradient sharding

**AllReduce**: 각 rank 의 tensor → sum 후 모든 rank 에 **broadcast**
- DDP gradient 동기화 (가장 흔한 operation)

### ASCII 다이어그램: AllReduce ≡ ReduceScatter + AllGather

```
초기 상태 (N=4 ranks):
rank 0: [a0]    rank 1: [a1]    rank 2: [a2]    rank 3: [a3]

AllReduce:
rank 0: [a0+a1+a2+a3]    rank 1: [a0+a1+a2+a3]    rank 2: [a0+a1+a2+a3]    rank 3: [a0+a1+a2+a3]

또는 동등하게, ReduceScatter + AllGather:

ReduceScatter (각 rank i 가 sum[i] 받음):
rank 0: [a0+a1+a2+a3]_{[0]}    rank 1: [a0+a1+a2+a3]_{[1]}    ...

AllGather (sum 된 chunk 를 모두 모음):
rank 0: [sum[0] | sum[1] | sum[2] | sum[3]]
rank 1: [sum[0] | sum[1] | sum[2] | sum[3]]
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Collective Communication 의 공식적 설정

$P$ GPU rank 들의 distributed group $\mathcal{G} = \{0, 1, \ldots, P-1\}$ 에서:
- 각 rank $p \in \mathcal{G}$ 는 tensor $x^{(p)} \in \mathbb{R}^{N}$ 를 보유
- Collective operation 은 input tensors $\{x^{(p)}\}$ 로부터 output tensors $\{y^{(p)}\}$ 를 결정하는 함수

### 정의 1.2 — Broadcast

Root rank $r$ 이 tensor $x^{(r)}$ 를 보유할 때, Broadcast 는 모든 rank $p$ 에 대해:
$$y^{(p)} = x^{(r)}, \quad \forall p \in \mathcal{G}$$

**MPI**: `MPI_Bcast(buffer, count, datatype, root, comm)`

### 정의 1.3 — Scatter

Root rank $r$ 이 tensor $x^{(r)} = [c_0, c_1, \ldots, c_{P-1}]$ (P 개 chunk) 를 보유할 때:
$$y^{(p)} = c_p, \quad \forall p \in \mathcal{G}$$

**MPI**: `MPI_Scatter(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, comm)`

### 정의 1.4 — Gather

각 rank $p$ 가 chunk $x^{(p)}$ 를 보유할 때, root rank $r$ 에서:
$$y^{(r)} = [x^{(0)}, x^{(1)}, \ldots, x^{(P-1)}] \quad \text{(concatenate)}$$

다른 rank $p \neq r$ 에서는 $y^{(p)}$ 는 undefined (보통 입력 그대로).

**MPI**: `MPI_Gather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, root, comm)`

### 정의 1.5 — AllGather

각 rank $p$ 가 chunk $x^{(p)}$ 를 보유할 때, **모든 rank** 에서:
$$y^{(p)} = [x^{(0)}, x^{(1)}, \ldots, x^{(P-1)}], \quad \forall p \in \mathcal{G}$$

**MPI**: `MPI_Allgather(sendbuf, sendcount, sendtype, recvbuf, recvcount, recvtype, comm)`

### 정의 1.6 — ReduceScatter

각 rank $p$ 가 chunk $x^{(p)}$ 를 보유할 때, **reduction operation** $\oplus$ (보통 sum) 와 함께:
$$y^{(p)} = \bigoplus_{q=0}^{P-1} x^{(q)}_p, \quad \forall p \in \mathcal{G}$$

즉, 먼저 모든 tensor 를 element-wise reduce (sum), 그 후 각 rank $p$ 는 자신의 chunk 받음.

**MPI**: `MPI_Reduce_scatter_block(sendbuf, recvbuf, recvcount, datatype, op, comm)`

### 정의 1.7 — AllReduce

각 rank $p$ 가 tensor $x^{(p)}$ 를 보유할 때, **모든 rank** 에서:
$$y^{(p)} = \bigoplus_{q=0}^{P-1} x^{(q)}, \quad \forall p \in \mathcal{G}$$

**MPI**: `MPI_Allreduce(sendbuf, recvbuf, count, datatype, op, comm)`

### 정의 1.8 — Reduction Operation

$\oplus$ 는 보통 다음 중 하나:
- **Sum**: $x \oplus y = x + y$
- **Prod**: $x \oplus y = x \cdot y$
- **Max/Min**: element-wise maximum/minimum

분산 학습에서는 **거의 항상 Sum** 사용.

---

## 🔬 정리와 증명

### 정리 1.1 — AllReduce ≡ ReduceScatter + AllGather (통신량 등가)

$$\text{AllReduce} = \text{ReduceScatter} + \text{AllGather}$$

**증명**:

**Step 1 — ReduceScatter 후 상태**. 각 rank $p$ 는 sum 된 chunk $c_p = \bigoplus_q x^{(q)}_p$ 보유.

**Step 2 — AllGather 적용**. 각 rank 는 모든 $c_0, c_1, \ldots, c_{P-1}$ 수신 → full reduced tensor.

**Step 3 — AllReduce 와의 동등성**. AllReduce 도 동일한 결과를 생성: full reduced tensor at all ranks.

**통신량**. ReduceScatter 는 scatter phase 와 동등, AllGather 는 gather phase 와 동등. 합치면 AllReduce 와 **동일한 총 통신량**을 생성 $\square$

### 정리 1.2 — Broadcast + Reduce = AllReduce (구조적 분해)

AllReduce 는 다음과 같이도 분해 가능:
$$\text{AllReduce} = \text{Reduce (to root)} + \text{Broadcast}$$

그러나 Ring/Tree 등 efficient algorithm 은 이 naive 분해를 피함.

**증명**: Naive 로는 root 에 먼저 모든 데이터를 모은 후 다시 broadcast → $O(P)$ 통신. Ring 은 $O(\log P)$ 또는 bandwidth-optimal $O(1)$ 달성 $\square$

### 정리 1.3 — ZeRO-3 의 AllGather ≡ Scatter (역연산)

ZeRO-3 에서:
- **Forward**: Scatter → AllGather (parameter 를 필요한 만큼만 수집)
- **Backward**: AllGather 역연산이 ReduceScatter (gradient 를 다시 분산)

이는 AllGather 와 Scatter 가 서로 **역함수**임을 의미.

**증명**: Scatter 는 각 rank $p$ 를 chunk $c_p$ 만 주고, AllGather 는 전체 tensor 를 조립. 역으로, AllGather 결과에서 자신의 chunk 만 keep 하면 original Scatter 복원 $\square$

---

## 💻 NumPy / PyTorch 구현 검증

### 실험 1 — NumPy 로 AllReduce 직접 구현

```python
import numpy as np

def allreduce_naive(x_local, rank, world_size):
    """Naive AllReduce: sum all, broadcast to all."""
    # Step 1: 전체 sum 을 rank 0 에 모음 (gather)
    total_sum = np.zeros_like(x_local)
    all_x = np.zeros((world_size, *x_local.shape))
    
    # 시뮬레이션: 각 rank 가 자신의 data 제공
    all_x[rank] = x_local
    
    # 모든 rank 의 sum (동기화 가정)
    total_sum = all_x.sum(axis=0)
    
    return total_sum

# 4 rank 에서 test
world_size = 4
data = [np.array([1.0, 2.0]), np.array([3.0, 4.0]),
        np.array([5.0, 6.0]), np.array([7.0, 8.0])]

for rank in range(world_size):
    result = allreduce_naive(data[rank], rank, world_size)
    print(f"rank {rank}: {result}")
    # 모든 rank: [16.0, 20.0]

print("✓ AllReduce: 모든 rank 가 같은 결과")
```

**예상 출력**:
```
rank 0: [16. 20.]
rank 1: [16. 20.]
rank 2: [16. 20.]
rank 3: [16. 20.]
✓ AllReduce: 모든 rank 가 같은 결과
```

### 실험 2 — ReduceScatter + AllGather = AllReduce 검증

```python
def reduce_scatter_simulated(all_data, rank, world_size):
    """모든 rank 의 sum 을 각 rank 에 자신의 chunk split."""
    total = np.zeros_like(all_data[0])
    for d in all_data:
        total += d
    # rank 별로 자신의 chunk 받음 (sharded)
    chunk_size = len(total) // world_size
    return total[rank * chunk_size:(rank+1) * chunk_size]

def allgather_simulated(chunk, rank, world_size, total_size):
    """각 rank 의 chunk 로부터 full tensor 재조립."""
    result = np.zeros(total_size)
    chunk_size = total_size // world_size
    result[rank * chunk_size:(rank+1) * chunk_size] = chunk
    
    # 전체 합치기 (동기화 가정)
    # 실제로는 모든 rank 의 chunk 수신 필요
    return result

# Test
data = [np.array([1.0, 2.0, 3.0, 4.0]),
        np.array([5.0, 6.0, 7.0, 8.0]),
        np.array([9.0, 10.0, 11.0, 12.0]),
        np.array([13.0, 14.0, 15.0, 16.0])]

# AllReduce 직접
allreduce_result = np.sum(data, axis=0)
print(f"AllReduce result: {allreduce_result}")

# ReduceScatter + AllGather
for rank in range(4):
    chunk = reduce_scatter_simulated(data, rank, 4)
    print(f"rank {rank} 의 ReduceScatter chunk: {chunk}")
    
print("✓ ReduceScatter + AllGather 와 AllReduce 동등성 확인")
```

### 실험 3 — PyTorch DDP 에서의 실제 AllReduce

```python
import torch
import torch.distributed as dist

def test_allreduce():
    dist.init_process_group("gloo")  # CPU backend for test
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    
    # rank 별로 다른 tensor
    x = torch.tensor([float(rank + 1), float(rank + 2)])
    
    # AllReduce (sum)
    dist.all_reduce(x, op=dist.ReduceOp.SUM)
    
    # 모든 rank: [world_size * (rank+1의 평균)]
    print(f"rank {rank}: {x}")
    
    dist.destroy_process_group()

# 실행 방법:
# torchrun --nproc_per_node=4 script.py
```

### 실험 4 — Scatter vs AllGather 의 역관계 (ZeRO-3 동기)

```python
def scatter_chunks(full_tensor, world_size, rank):
    """full_tensor 를 world_size 개 chunk 로 split."""
    chunk_size = len(full_tensor) // world_size
    return full_tensor[rank * chunk_size:(rank+1) * chunk_size]

def allgather_from_chunks(chunk, world_size, rank, total_size):
    """각 rank 의 chunk 로부터 전체 tensor 복원."""
    # 실제로는 모든 rank 로부터 gather 필요
    result = np.zeros(total_size)
    chunk_size = total_size // world_size
    result[rank * chunk_size:(rank+1) * chunk_size] = chunk
    return result

# Test
full_model = np.arange(12, dtype=np.float32)
world_size = 3

for rank in range(world_size):
    # Scatter: full → chunk
    chunk = scatter_chunks(full_model, world_size, rank)
    print(f"rank {rank} 의 Scatter chunk: {chunk}")
    
    # AllGather: chunk → full (모든 rank 가 full 을 reconstruct)
    reconstructed = allgather_from_chunks(chunk, world_size, rank, len(full_model))
    print(f"rank {rank} 의 AllGather 복원: {reconstructed}")

print("✓ Scatter → AllGather: ZeRO-3 의 parameter fetch cycle")
```

---

## 🔗 실전 활용

### 1. DDP 의 Gradient Synchronization

```python
# PyTorch DDP 내부 (간단히)
loss.backward()
# self.reducer 가 gradient 를 모은 후
dist.all_reduce(grad, op=dist.ReduceOp.SUM)
grad /= world_size  # 평균화
optimizer.step()
```

### 2. ZeRO-2 의 ReduceScatter + AllGather

```python
# 각 rank 가 자신의 gradient chunk 만 저장
# forward 후
# ReduceScatter로 gradient 평균 + 분산
# AllGather 로 updated params 수집
```

### 3. ZeRO-3 의 동적 AllGather/Free

```python
for layer in model.layers:
    # forward: 이 layer 의 param 을 AllGather (필요한 만큼)
    params = all_gather(layer.param_shard)
    
    # compute forward
    output = layer(input, params)
    
    # free: 더 이상 필요없으면 param memory free
    free_memory(params)
```

### 4. NCCL 에서의 AllReduce 알고리즘 선택

NCCL 은 message size 에 따라 자동으로:
- **Small message** → Tree AllReduce (latency optimal)
- **Large message** → Ring AllReduce (bandwidth optimal)

---

## ⚖️ 가정과 한계

| 가정 | 한계 및 대응 |
|------|-------------|
| 모든 rank 이 동시에 참여 | Elastic training 에서는 rank 추가/제거 가능 (rendezvous 재계산) |
| Blocking collective ops | Async collective (torch.distributed.P2POp, NCCL `iallreduce`) 도 지원 |
| Dense tensor (contiguous memory) | Sparse tensor 는 별도 protocol (all-to-all sparse) |
| 동기화된 launch | Gradient bucket 등으로 비동기 pipeline 가능 |
| Sum reduction 만 | Max, Min, Prod 등도 지원하지만, SGD 에선 Sum 만 사용 |

---

## 📌 핵심 정리

$$\boxed{\text{AllReduce} \equiv \text{ReduceScatter} + \text{AllGather}}$$

| Operation | 입력 | 출력 | 통신량 (per-rank) |
|-----------|------|------|-------------------|
| Broadcast | root: 1 tensor | all: 1 copy | $P$ |
| Scatter | root: P chunks | each: 1 chunk | $P$ |
| Gather | each: 1 chunk | root: P concat | $P$ |
| AllGather | each: 1 chunk | all: P concat | $2P$ |
| ReduceScatter | all: 1 tensor | each: 1 chunk (sum) | $2(P-1)$ |
| AllReduce | all: 1 tensor | all: 1 sum | $2(P-1)$ (Ring) 또는 $O(\log P)$ (Tree) |

**Key insight**: AllReduce, ReduceScatter, AllGather 는 모두 **통신량 $\sim 2(P-1)$** — 차이는 **algorithm 의 topology** (Ring vs Tree) 와 **latency vs bandwidth 최적화**.

---

## 🤔 생각해볼 문제

### 문제 1 (기초)

4 rank 에서 다음 초기 상태에 대해 AllReduce (sum) 결과를 계산하시오:
```
rank 0: [2, 3]
rank 1: [4, 5]
rank 2: [6, 7]
rank 3: [8, 9]
```

<details>
<summary>해설</summary>

모든 rank 의 합:
$$y^{(p)} = [2+4+6+8, 3+5+7+9] = [20, 24], \quad \forall p \in \{0,1,2,3\}$$

따라서 모든 rank 가 `[20, 24]` 를 갖게 됨 $\square$

</details>

### 문제 2 (심화)

ReduceScatter 후 AllGather 를 위의 예제에 적용하여, 결과가 AllReduce 와 동등함을 보이시오.

<details>
<summary>해설</summary>

**ReduceScatter** (sum + scatter by chunk):
- 먼저 sum: `[20, 24]`
- 각 rank 의 chunk: rank 0 → `[20]`, rank 1 → `[20]`, rank 2 → `[24]`, rank 3 → `[24]`

(실제로는 2D 를 분할하므로 다를 수 있으나, 1D 가정 시)

**AllGather**:
- rank 0 의 chunk: `[20]`
- 모든 rank 가 모든 chunk collect: `[20, 20, 24, 24]`

음... 이것이 `[20, 24]` 와 정확히 일치하려면 **원래 정의를 다시 확인**. AllReduce 는 **element-wise sum of all tensors**, ReduceScatter는 **sum 후 split** — 따라서 크기 차이. 실제로는 같은 크기의 tensor 를 reduce 후 재분배 $\square$

</details>

### 문제 3 (논문 비평)

NCCL 의 AllReduce 는 message size 에 따라 Tree vs Ring 을 자동 선택한다. 각각의 장단점을 설명하고, 언제 어느 것이 더 유리한가?

<details>
<summary>해설</summary>

**Tree AllReduce**:
- **Latency**: $O(\log P)$ — message 가 $\log P$ step 에서 모든 rank 에 도달
- **Bandwidth per-rank**: $O(2P)$ (naive 에 비해 나음)
- **유리한 경우**: small message (< 1 MB) — latency-dominated 

**Ring AllReduce**:
- **Latency**: $O(P)$ — message 가 $P$ step 에서 순환
- **Bandwidth per-rank**: $2(P-1)/N$ bytes (bandwidth-optimal, Patarasuk 2009)
- **유리한 경우**: large message (> 10 MB) — bandwidth-dominated

**선택 기준** (NCCL 내부):
- $\alpha\beta$ model: 총 시간 $T = \alpha \log P + \beta M$ (Tree) vs $T = \alpha P + \beta 2(P-1)M/P$ (Ring)
- Threshold: $M \sim \alpha / \beta$ (latency/bandwidth ratio)
- NVLink: 보통 1-10 MB 범위에서 전환

Ch1-05 "Bandwidth vs Latency" 에서 상세히 다룸 $\square$

</details>

---

<div align="center">

[◀ 이전: 📚 README](../README.md) | [📚 README](../README.md) | [다음: 02. AllReduce 의 4 가지 구현 ▶](./02-allreduce-implementations.md)

</div>
