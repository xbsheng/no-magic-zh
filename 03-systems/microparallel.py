"""
超出单设备内存的模型如何进行分布式训练——张量并行（Tensor Parallelism）、流水线并行
（Pipeline Parallelism）以及通信开销，通过一个 4 层 MLP 进行端到端演示。
"""
# 参考文献：Shoeybi et al., "Megatron-LM: Training Multi-Billion Parameter Language Models
# Using Model Parallelism" (2019). https://arxiv.org/abs/1909.08053
# Huang et al., "GPipe: Efficient Training of Giant Neural Networks using Pipeline
# Parallelism" (2019). https://arxiv.org/abs/1811.06965

from __future__ import annotations

import math
import random
import time

random.seed(42)


# === 常量与超参数 ===

# 用于二维分类的 4 层 MLP。4 层是流水线拆分（2+2）有意义的最小层数，
# 同时张量拆分也能展示 all-reduce 的开销。
INPUT_DIM = 2
HIDDEN_DIM = 16
OUTPUT_DIM = 2
N_LAYERS = 4

LEARNING_RATE = 0.1
NUM_STEPS = 300
BATCH_SIZE = 16
N_SAMPLES = 200
N_MICRO_BATCHES = 2  # 将每个批次拆分以减少流水线气泡

# 路标：生产模型使用数千维的 HIDDEN_DIM（GPT-3：12288），分布在数百个 GPU 上。
# 我们 16 维的隐藏层保留了算法结构——拆分、all-reduce、流水线分阶段——
# 同时保持运行时间在一分钟以内。


# === 标量自动微分引擎 ===

# 每种策略都使用相同的基本操作构建计算图——
# 并行化的区别在于权重（Weight）如何分区，以及数值如何在"设备"之间传输。

class Value:
    """支持反向模式自动微分的标量。"""
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data: float, children: tuple = (), local_grads: tuple = ()) -> None:
        self.data = float(data)
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        # d(a*b)/da = b, d(a*b)/db = a
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, exponent: float) -> Value:
        # d(x^n)/dx = n * x^(n-1)
        return Value(self.data ** exponent, (self,), (exponent * self.data ** (exponent - 1),))

    def __neg__(self) -> Value: return self * -1
    def __radd__(self, other: float) -> Value: return self + other
    def __sub__(self, other: Value | float) -> Value: return self + (-other)
    def __rsub__(self, other: float) -> Value: return other + (-self)
    def __rmul__(self, other: float) -> Value: return self * other
    def __truediv__(self, other: Value | float) -> Value: return self * (other ** -1)
    def __rtruediv__(self, other: float) -> Value: return other * (self ** -1)

    def relu(self) -> Value:
        return Value(max(0.0, self.data), (self,), (float(self.data > 0),))

    def exp(self) -> Value:
        e = math.exp(min(self.data, 80.0))  # 截断防止溢出
        return Value(e, (self,), (e,))

    def log(self) -> Value:
        clamped = max(self.data, 1e-12)
        return Value(math.log(clamped), (self,), (1.0 / clamped,))

    def backward(self) -> None:
        """反向模式自动微分：拓扑排序后进行链式法则传播。"""
        topo: list[Value] = []
        visited: set[int] = set()
        def build_topo(v: Value) -> None:
            vid = id(v)
            if vid not in visited:
                visited.add(vid)
                for child in v._children:
                    build_topo(child)
                topo.append(v)
        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            for child, lg in zip(v._children, v._local_grads):
                child.grad += lg * v.grad  # 链式法则：dL/dchild += dL/dv * dv/dchild


# === 数据集：同心环 ===

# 二维平面上的两个同心环——线性不可分（没有直线能将内圆与外环分开）。
# 需要组合多个 ReLU 区域才能分类。

def make_rings_data(n: int) -> tuple[list[list[float]], list[int]]:
    """生成同心环数据（类别 0 = 内环，类别 1 = 外环）。"""
    xs: list[list[float]] = []
    ys: list[int] = []
    for _ in range(n // 2):
        # 内环：半径约 0.3
        a = random.uniform(0, 2 * math.pi)
        r = 0.3 + random.gauss(0, 0.08)
        xs.append([r * math.cos(a), r * math.sin(a)])
        ys.append(0)
        # 外环：半径约 0.8
        a = random.uniform(0, 2 * math.pi)
        r = 0.8 + random.gauss(0, 0.08)
        xs.append([r * math.cos(a), r * math.sin(a)])
        ys.append(1)
    return xs, ys


# === 权重初始化与基本操作 ===

# Kaiming 初始化：std = sqrt(2 / fan_in) 使激活值方差在各层间大致保持恒定，
# 防止 4 层网络中的梯度（Gradient）消失/爆炸问题。

def make_weights(rows: int, cols: int) -> list[list[Value]]:
    std = math.sqrt(2.0 / rows)
    return [[Value(random.gauss(0, std)) for _ in range(cols)] for _ in range(rows)]

def make_bias(size: int) -> list[Value]:
    return [Value(0.0) for _ in range(size)]

def linear_forward(x: list[Value], W: list[list[Value]], b: list[Value]) -> list[Value]:
    """y = x @ W + b。所有策略共用的基本构建模块。"""
    result = []
    for j in range(len(b)):
        acc = b[j]
        for i in range(len(x)):
            acc = acc + x[i] * W[i][j]  # 点积：sum_i(x_i * W_ij)
        result.append(acc)
    return result

def relu_forward(x: list[Value]) -> list[Value]:
    return [v.relu() for v in x]

def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax：在取指数前减去最大值。"""
    max_val = max(v.data for v in logits)
    exps = [(v - max_val).exp() for v in logits]
    total = exps[0]
    for e in exps[1:]:
        total = total + e
    return [e / total for e in exps]

def cross_entropy_loss(probs: list[Value], target: int) -> Value:
    return -probs[target].log()


# === 通信追踪器 ===

# 核心检测工具，使并行化的开销可视化。在真实的分布式训练中，
# 通信是瓶颈——计算很快，互连带宽（NVLink、InfiniBand）是有限的。

class CommTracker:
    """追踪设备间通信：通信轮次和传输的浮点数数量。"""
    def __init__(self) -> None:
        self.rounds = 0
        self.floats_transferred = 0

    def transfer(self, n_floats: int) -> None:
        self.rounds += 1
        self.floats_transferred += n_floats


# === 设备抽象 ===

# "设备"是一个存储权重的字典。在真实系统中，每个设备是一个拥有自己 HBM 的 GPU。
# 在 Python 中在字典之间移动数据很简单，但在生产环境中需要通过 NVLink 进行
# NCCL all-reduce，并且会占据训练时间的主要部分。

def make_layer_dims() -> list[int]:
    return [INPUT_DIM] + [HIDDEN_DIM] * (N_LAYERS - 1) + [OUTPUT_DIM]


# === 策略 1：单设备基线 ===

# 所有权重在一个设备上。无通信。用作衡量并行化开销的参考基线。

def init_single_device() -> tuple[dict, list]:
    device: dict = {"weights": {}}
    params: list = []
    dims = make_layer_dims()
    for i in range(N_LAYERS):
        W = make_weights(dims[i], dims[i + 1])
        b = make_bias(dims[i + 1])
        device["weights"][f"W{i}"] = W
        device["weights"][f"b{i}"] = b
        params.extend([v for row in W for v in row])
        params.extend(b)
    return device, params

def forward_single(device: dict, x: list[Value]) -> list[Value]:
    h = x
    for i in range(N_LAYERS):
        h = linear_forward(h, device["weights"][f"W{i}"], device["weights"][f"b{i}"])
        if i < N_LAYERS - 1:  # 隐藏层使用 ReLU，输出层为原始 logits
            h = relu_forward(h)
    return h


# === 策略 2：张量并行 ===

# 将每层的权重矩阵按列拆分到 2 个设备上。
#
# 数学原理：W = [W_0 | W_1]（按列拆分）
#   y_0 = x @ W_0  （设备 0 计算左半部分）
#   y_1 = x @ W_1  （设备 1 计算右半部分）
#   y   = [y_0 | y_1]（all-gather 重建完整向量）
#
# 每一层都需要一次 all-gather，使两个设备都拥有完整的激活向量作为下一层的输入。
# 这就是通信开销。
#
# 路标：Megatron-LM 对第一个 MLP 线性层按列拆分，对第二个按行拆分，
# 从而每对线性层少一次 all-reduce。我们的简化方法每层都需要 all-gather，
# 但更易于理解。

def init_tensor_parallel() -> tuple[list[dict], list]:
    dev0: dict = {"weights": {}}
    dev1: dict = {"weights": {}}
    all_params: list = []
    dims = make_layer_dims()
    for i in range(N_LAYERS):
        W_full = make_weights(dims[i], dims[i + 1])
        b_full = make_bias(dims[i + 1])
        half = dims[i + 1] // 2
        # 按列拆分：设备 0 获取 [0..half)，设备 1 获取 [half..out)
        dev0["weights"][f"W{i}"] = [[W_full[r][c] for c in range(half)] for r in range(dims[i])]
        dev1["weights"][f"W{i}"] = [[W_full[r][c] for c in range(half, dims[i+1])] for r in range(dims[i])]
        dev0["weights"][f"b{i}"] = b_full[:half]
        dev1["weights"][f"b{i}"] = b_full[half:]
        for row in W_full:
            all_params.extend(row)
        all_params.extend(b_full)
    return [dev0, dev1], all_params

def forward_tensor_parallel(
    devices: list[dict], x: list[Value], comm: CommTracker
) -> list[Value]:
    """每一层：两个设备各计算一半的列，通过 all-gather 重建完整结果。"""
    h = x
    dev0, dev1 = devices
    for i in range(N_LAYERS):
        partial0 = linear_forward(h, dev0["weights"][f"W{i}"], dev0["weights"][f"b{i}"])
        partial1 = linear_forward(h, dev1["weights"][f"W{i}"], dev1["weights"][f"b{i}"])
        # All-gather：每个设备将自己的半部分发送给另一个。在 NCCL 中这是一次
        # 集合操作。开销：每个设备发送 half_dim 个浮点数 = 总共 half_dim * 2。
        comm.transfer(len(partial0) * 2)
        h = partial0 + partial1  # 列表拼接重建完整向量
        if i < N_LAYERS - 1:
            h = relu_forward(h)
    return h


# === 策略 3：流水线并行 ===

# 第 0-1 层在设备 0 上，第 2-3 层在设备 1 上。激活值前向流动
# （设备 0 → 设备 1）；梯度反向流动（设备 1 → 设备 0）。
#
# 根本问题：流水线气泡。当设备 0 计算第 0-1 层的前向传播时，设备 1 空闲；
# 当设备 1 计算第 2-3 层的反向传播（Backpropagation）时，设备 0 空闲。
#
# GPipe 的解决方案：将批次拆分为微批次。设备 0 前向传播微批次 0，
# 然后立即开始微批次 1。设备 1 可以在设备 0 处理微批次 1 时
# 开始微批次 0 的前向传播。更多微批次 → 更少的空闲时间。

def init_pipeline_parallel() -> tuple[list[dict], list]:
    dev0: dict = {"weights": {}}
    dev1: dict = {"weights": {}}
    all_params: list = []
    dims = make_layer_dims()
    for i in range(N_LAYERS):
        W = make_weights(dims[i], dims[i + 1])
        b = make_bias(dims[i + 1])
        dev = dev0 if i < N_LAYERS // 2 else dev1
        dev["weights"][f"W{i}"] = W
        dev["weights"][f"b{i}"] = b
        for row in W:
            all_params.extend(row)
        all_params.extend(b)
    return [dev0, dev1], all_params

def forward_pipeline_stage(device: dict, x: list[Value], layer_range: range) -> list[Value]:
    """通过连续的层子集进行前向传播（一个流水线阶段）。"""
    h = x
    for i in layer_range:
        h = linear_forward(h, device["weights"][f"W{i}"], device["weights"][f"b{i}"])
        if i < N_LAYERS - 1:
            h = relu_forward(h)
    return h

def forward_pipeline(
    devices: list[dict], x: list[Value], comm: CommTracker
) -> list[Value]:
    """阶段 0（第 0-1 层）→ 发送激活值 → 阶段 1（第 2-3 层）。"""
    h = forward_pipeline_stage(devices[0], x, range(0, N_LAYERS // 2))
    comm.transfer(len(h))  # 阶段边界的激活值传输
    return forward_pipeline_stage(devices[1], h, range(N_LAYERS // 2, N_LAYERS))


# === 训练循环 ===

def train_step(params: list, loss: Value) -> None:
    """反向传播（Backpropagation）+ SGD 更新。使用 SGD（而非 Adam）使内存追踪更真实——
    并行化的比较重点在于通信，而非优化器状态。"""
    for p in params:
        p.grad = 0.0
    loss.backward()
    for p in params:
        p.data -= LEARNING_RATE * p.grad

def compute_batch_loss(forward_fn, batch_x: list[list[float]], batch_y: list[int]) -> Value:
    total_loss = Value(0.0)
    for x_raw, y in zip(batch_x, batch_y):
        x = [Value(v) for v in x_raw]
        probs = softmax(forward_fn(x))
        total_loss = total_loss + cross_entropy_loss(probs, y)
    return total_loss * (1.0 / len(batch_x))

def evaluate(forward_fn, xs: list[list[float]], ys: list[int]) -> float:
    correct = sum(1 for x_raw, y in zip(xs, ys)
                  if (0 if forward_fn([Value(v) for v in x_raw])[0].data >
                      forward_fn([Value(v) for v in x_raw])[1].data else 1) == y)
    return correct / len(ys)

def evaluate_fast(forward_fn, xs: list[list[float]], ys: list[int]) -> float:
    """评估准确率，避免重复前向传播。"""
    correct = 0
    for x_raw, y in zip(xs, ys):
        logits = forward_fn([Value(v) for v in x_raw])
        if (0 if logits[0].data > logits[1].data else 1) == y:
            correct += 1
    return correct / len(ys)

def train_strategy(
    name: str, forward_fn, params: list,
    xs: list[list[float]], ys: list[int], comm: CommTracker,
) -> tuple[float, float]:
    """训练（Training）NUM_STEPS 步，返回 (最终准确率, 用时秒数)。"""
    print(f"\n{'=' * 60}\n训练：{name}\n{'=' * 60}")
    n = len(xs)
    t0 = time.time()
    for step in range(NUM_STEPS):
        indices = [random.randint(0, n - 1) for _ in range(BATCH_SIZE)]
        loss = compute_batch_loss(forward_fn, [xs[i] for i in indices], [ys[i] for i in indices])
        train_step(params, loss)
        if step % 50 == 0 or step == NUM_STEPS - 1:
            acc = evaluate_fast(forward_fn, xs, ys)
            print(f"  步骤 {step:4d} | 损失（Loss）={loss.data:.4f} | 准确率={acc:.1%}"
                  f" | 通信轮次={comm.rounds}，浮点数={comm.floats_transferred}")
    elapsed = time.time() - t0
    final_acc = evaluate_fast(forward_fn, xs, ys)
    print(f"  最终准确率：{final_acc:.1%}（{elapsed:.2f}s）")
    return final_acc, elapsed


# === 流水线并行与微批次 ===

# 不是对整个批次进行一次前向-反向传播，而是拆分为 M 个微批次，
# 累积梯度，然后进行一次更新。数学上等价于全批次训练，
# 但流水线利用率从 50% 提升到 M/(M+1)。

def train_pipeline_microbatch(
    devices: list[dict], params: list,
    xs: list[list[float]], ys: list[int],
    comm: CommTracker, n_micro: int,
) -> tuple[float, float]:
    print(f"\n{'=' * 60}\n训练：流水线并行（{n_micro} 个微批次）\n{'=' * 60}")
    n = len(xs)
    t0 = time.time()
    dev0, dev1 = devices
    for step in range(NUM_STEPS):
        indices = [random.randint(0, n - 1) for _ in range(BATCH_SIZE)]
        bx = [xs[i] for i in indices]
        by = [ys[i] for i in indices]
        for p in params:
            p.grad = 0.0
        micro_size = BATCH_SIZE // n_micro
        total_loss_val = 0.0
        # 在真实系统中，微批次 k+1 的阶段 0 与微批次 k 的阶段 1 重叠执行。
        # 我们模拟的是梯度累积的语义，而非重叠的时序。
        for mb in range(n_micro):
            mb_x = bx[mb * micro_size : (mb + 1) * micro_size]
            mb_y = by[mb * micro_size : (mb + 1) * micro_size]
            micro_loss = Value(0.0)
            for x_raw, y in zip(mb_x, mb_y):
                x = [Value(v) for v in x_raw]
                h = forward_pipeline_stage(dev0, x, range(0, N_LAYERS // 2))
                comm.transfer(len(h))  # 激活值传输：设备 0 → 设备 1
                logits = forward_pipeline_stage(dev1, h, range(N_LAYERS // 2, N_LAYERS))
                micro_loss = micro_loss + cross_entropy_loss(softmax(logits), y)
            micro_loss = micro_loss * (1.0 / len(mb_x))
            micro_loss.backward()  # 累积到 .grad（不会覆盖）
            total_loss_val += micro_loss.data
            comm.transfer(HIDDEN_DIM)  # 梯度传输：设备 1 → 设备 0
        # 对累积的梯度取平均，然后更新
        for p in params:
            p.data -= LEARNING_RATE * p.grad / n_micro
        if step % 50 == 0 or step == NUM_STEPS - 1:
            fwd = lambda x: forward_pipeline(devices, x, CommTracker())
            acc = evaluate_fast(fwd, xs, ys)
            print(f"  步骤 {step:4d} | 损失={total_loss_val / n_micro:.4f} | 准确率={acc:.1%}"
                  f" | 通信轮次={comm.rounds}，浮点数={comm.floats_transferred}")
    elapsed = time.time() - t0
    fwd_eval = lambda x: forward_pipeline(devices, x, CommTracker())
    final_acc = evaluate_fast(fwd_eval, xs, ys)
    print(f"  最终准确率：{final_acc:.1%}（{elapsed:.2f}s）")
    return final_acc, elapsed


# === 流水线气泡分析 ===

# 气泡比例 = (K-1) / (K-1+M)，其中 K=阶段数，M=微批次数。
# 直觉：第一个阶段必须完成一个微批次，第二个阶段才能开始。
# 更多的微批次会分摊这个启动开销。在极限情况下（M → ∞），气泡消失。

def compute_bubble_fraction(n_stages: int, n_micro: int) -> float:
    return (n_stages - 1) / (n_stages - 1 + n_micro)

def print_pipeline_schedule(n_stages: int, n_micro: int) -> None:
    """ASCII 可视化：F=前向传播，B=反向传播，--=空闲（气泡）。"""
    print(f"\n--- {n_stages} 个阶段，{n_micro} 个微批次 ---")
    total_fwd = n_stages + n_micro - 1
    total_slots = total_fwd * 2
    grid: list[list[str]] = [["    "] * total_slots for _ in range(n_stages)]
    # 前向传播：阶段 s 在时刻 s + m 处理微批次 m
    for m in range(n_micro):
        for s in range(n_stages):
            grid[s][s + m] = f"F{m:>2} "
    # 反向传播：前向的镜像，偏移到所有前向传播完成之后
    for m in range(n_micro):
        for s in range(n_stages):
            grid[s][total_fwd + (n_stages - 1 - s) + m] = f"B{m:>2} "
    header = "时间 -> " + "".join(f"{t:>4}" for t in range(total_slots))
    print(header)
    for s in range(n_stages):
        cells = "".join(f"[{grid[s][t]}]" if grid[s][t].strip() else "[ -- ]"
                        for t in range(total_slots))
        print(f"设备 {s}：{cells}")
    print(f"气泡：{compute_bubble_fraction(n_stages, n_micro):.0%}")


# === 主函数：运行所有策略并比较 ===

def main() -> None:
    print("=" * 60)
    print("  模型并行（Model Parallelism）模拟")
    print("  同心环上的 4 层 MLP，3 种策略对比")
    print("=" * 60)

    xs, ys = make_rings_data(N_SAMPLES)
    print(f"\n数据集：{N_SAMPLES} 个数据点（同心环），{OUTPUT_DIM} 个类别")
    print(f"模型：{N_LAYERS} 层 MLP，hidden_dim={HIDDEN_DIM}")
    print(f"训练：{NUM_STEPS} 步，batch_size={BATCH_SIZE}，学习率(lr)={LEARNING_RATE}")

    # 在每种策略前重置随机种子，确保权重初始化完全相同。
    # 任何准确率差异都来自并行化机制（浮点运算顺序），
    # 而非不同的随机初始化。

    # --- 策略 1：单设备 ---
    random.seed(42)
    xs, ys = make_rings_data(N_SAMPLES)
    random.seed(100)
    device_single, params_single = init_single_device()
    print(f"参数（Parameter）数量：{len(params_single)}")
    comm_none = CommTracker()
    fwd_single = lambda x: forward_single(device_single, x)
    acc_single, time_single = train_strategy(
        "单设备（基线）", fwd_single, params_single, xs, ys, comm_none)

    # --- 策略 2：张量并行 ---
    random.seed(100)
    devices_tp, params_tp = init_tensor_parallel()
    comm_tp = CommTracker()
    fwd_tp = lambda x: forward_tensor_parallel(devices_tp, x, comm_tp)
    acc_tp, time_tp = train_strategy(
        "张量并行（2 个设备）", fwd_tp, params_tp, xs, ys, comm_tp)

    # --- 策略 3：流水线并行 ---
    random.seed(100)
    devices_pp, params_pp = init_pipeline_parallel()
    comm_pp = CommTracker()
    fwd_pp = lambda x: forward_pipeline(devices_pp, x, comm_pp)
    acc_pp, time_pp = train_strategy(
        "流水线并行（2 个设备）", fwd_pp, params_pp, xs, ys, comm_pp)

    # --- 策略 4：流水线 + 微批次 ---
    random.seed(100)
    devices_mb, params_mb = init_pipeline_parallel()
    comm_mb = CommTracker()
    acc_mb, time_mb = train_pipeline_microbatch(
        devices_mb, params_mb, xs, ys, comm_mb, N_MICRO_BATCHES)

    # === 流水线气泡可视化 ===
    print(f"\n{'=' * 60}\n  流水线气泡分析\n{'=' * 60}")
    # 改变微批次数量展示微批次如何减少气泡
    print_pipeline_schedule(2, 1)   # 50% 气泡
    print_pipeline_schedule(2, 2)   # 33% 气泡
    print_pipeline_schedule(2, 4)   # 20% 气泡
    # 路标：PipeDream 将微批次 k+1 的前向传播与微批次 k 的反向传播重叠执行，
    # 进一步减少气泡。我们展示的是更简单的 GPipe 调度方式，
    # 即所有前向传播完成后才开始反向传播。

    # === 对比表格 ===
    bubble_pp = compute_bubble_fraction(2, 1)
    bubble_mb = compute_bubble_fraction(2, N_MICRO_BATCHES)
    print(f"\n{'=' * 60}\n  对比总结\n{'=' * 60}")
    print(f"\n{'策略':<35} {'设备':>3} {'通信':>7} {'浮点数':>8} "
          f"{'气泡':>6} {'准确率':>6} {'用时':>6}")
    print("-" * 73)
    rows = [
        ("单设备",               1, 0,              0,                       0.0,      acc_single, time_single),
        ("张量并行",             2, comm_tp.rounds,  comm_tp.floats_transferred, 0.0,  acc_tp,     time_tp),
        ("流水线并行",           2, comm_pp.rounds,  comm_pp.floats_transferred, bubble_pp, acc_pp, time_pp),
        (f"流水线 + {N_MICRO_BATCHES} 微批次", 2, comm_mb.rounds,
         comm_mb.floats_transferred, bubble_mb, acc_mb, time_mb),
    ]
    for name, dev, comm_r, floats, bub, acc, t in rows:
        print(f"{name:<35} {dev:>3} {comm_r:>7} {floats:>8} "
              f"{bub:>5.0%} {acc:>5.1%} {t:>5.1f}s")

    # === 核心要点 ===
    print(f"""
{'=' * 60}
  核心要点
{'=' * 60}

1. 张量并行将每一层拆分到多个设备上。
   - 每层需要 all-reduce：传输了 {comm_tp.floats_transferred} 个浮点数。
   - 通信量随层数 × 步数 × batch_size 增长。
   - 准确率与基线一致（相同的数学运算，不同的执行顺序）。
   - 最适合：单设备内存无法容纳的宽层。

2. 流水线并行将各层分布到多个设备上。
   - 仅在阶段边界通信：{comm_pp.floats_transferred} 个浮点数。
   - 流水线气泡浪费 {bubble_pp:.0%} 的计算量（1 个微批次）。
   - 微批次将气泡减少到 {bubble_mb:.0%}（{N_MICRO_BATCHES} 个微批次）。
   - 最适合：单设备内存无法容纳的深层模型。

3. 通信是瓶颈。
   - 张量并行的数据传输量约为流水线并行的 {comm_tp.floats_transferred / max(comm_pp.floats_transferred, 1):.0f} 倍。
   - 在大规模场景下，互连带宽（NVLink：900 GB/s，InfiniBand：400 Gb/s）
     决定了在通信占主导前能使用多少个设备。

路标：现代大模型训练使用 3D 并行——数据并行（跨组复制模型）、
张量并行（在节点内的 GPU 间拆分）、流水线并行（跨节点拆分）。
设计最优的分区方案本身就是一个活跃的研究问题（Alpa、FlexFlow）。
""")


if __name__ == "__main__":
    main()
