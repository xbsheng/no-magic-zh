"""
如何在相同硬件上训练深度翻倍的模型——通过在反向传播过程中重新计算激活值，以计算换内存。
"""
# 参考文献：Chen et al., "Training Deep Nets with Sublinear Memory Cost" (2016)
# https://arxiv.org/abs/1604.06174
#
# 标准反向传播（Backpropagation）在前向传播（Forward Pass）过程中存储每一个中间激活值，
# 以便在反向传播时使用。对于 n 层网络，这需要 O(n) 的内存。
# 梯度检查点（Checkpointing）仅在 sqrt(n) 个均匀间隔的"检查点"层保存激活值，
# 然后在反向传播过程中重新计算检查点之间的激活值。这将内存降低到 O(sqrt(n))，
# 代价是每个分段多一次前向传播（总计约 2 倍计算量）。
#
# 路标：PyTorch 将此实现为 torch.utils.checkpoint.checkpoint()。在训练（Training）
# 大型 Transformer（GPT-3、LLaMA、Gemini）时会常规使用，因为 GPU 内存
# 是瓶颈约束，而非计算时间。

from __future__ import annotations

import math
import random
import time

random.seed(42)


# === 常量和超参数 ===

N_LAYERS = 10          # 足够深以体现内存节省的效果
HIDDEN_DIM = 8         # 每个隐藏层的宽度
N_CLASSES = 4          # 数据集中同心环的数量
N_SAMPLES = 200        # 训练样本数
LEARNING_RATE = 0.05   # SGD 学习率（Learning Rate）
NUM_STEPS = 80         # 训练迭代次数（两种方法运行相同的步数）

# 检查点放置：每 sqrt(n) 层设置一个检查点可获得最优的内存-计算权衡。
# 对于 10 层，sqrt(10) ≈ 3.16，因此每 3 层设置一个检查点。
# 被检查的层：0（输入）、3、6、9 —— 存储 4 个而非全部 11 个。
CHECKPOINT_EVERY = int(math.isqrt(N_LAYERS)) or 1


# === 合成数据集 ===
# 同心环：每个类别是不同半径的一个环。
# 足够简单以便学习，又足够复杂以需要深层网络。

def make_rings(n_samples: int, n_classes: int) -> tuple[list[list[float]], list[int]]:
    """生成排列成同心环的二维点，每个类别对应一个环。

    每个环的半径为 (class_id + 1)，并添加高斯噪声。
    这创建了一个需要非线性决策边界的分类问题——线性模型无法分离同心环。
    """
    xs: list[list[float]] = []
    ys: list[int] = []
    per_class = n_samples // n_classes

    for class_id in range(n_classes):
        radius = (class_id + 1) * 1.0
        for _ in range(per_class):
            angle = random.uniform(0, 2 * math.pi)
            noise = random.gauss(0, 0.15)
            x = (radius + noise) * math.cos(angle)
            y = (radius + noise) * math.sin(angle)
            xs.append([x, y])
            ys.append(class_id)

    return xs, ys


# === 标量自动微分引擎 ===

_value_count = 0


class Value:
    """带有反向模式自动微分和内存追踪的标量。

    与标准的 Value 类相同（见 01-foundations/microgpt.py），
    增加了一个全局计数器来追踪对象创建以衡量内存使用。
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data: float, children: tuple[Value, ...] = (), local_grads: tuple[float, ...] = ()):
        global _value_count
        _value_count += 1
        self.data = data
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, exponent: float) -> Value:
        return Value(self.data ** exponent, (self,), (exponent * self.data ** (exponent - 1),))

    def __neg__(self) -> Value:
        return self * -1

    def __radd__(self, other: float) -> Value:
        return self + other

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __rsub__(self, other: float) -> Value:
        return other + (-self)

    def __rmul__(self, other: float) -> Value:
        return self * other

    def __truediv__(self, other: Value | float) -> Value:
        return self * (other ** -1)

    def __rtruediv__(self, other: float) -> Value:
        return other * (self ** -1)

    def relu(self) -> Value:
        return Value(max(0.0, self.data), (self,), (float(self.data > 0),))

    def exp(self) -> Value:
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self) -> Value:
        return Value(math.log(self.data), (self,), (1.0 / self.data,))

    def backward(self) -> None:
        """反向模式自动微分：先拓扑排序，再反向应用链式法则。"""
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
                child.grad += lg * v.grad


def reset_value_count() -> None:
    global _value_count
    _value_count = 0


def get_value_count() -> int:
    return _value_count


# === MLP 定义 ===

def make_layer_weights(n_in: int, n_out: int) -> list[list[Value]]:
    """Xavier 初始化权重矩阵：std = sqrt(2 / (n_in + n_out))。

    Xavier 初始化使激活值的方差在各层之间保持大致恒定，
    这对深层网络至关重要。没有它，激活值会爆炸或消失。
    """
    std = math.sqrt(2.0 / (n_in + n_out))
    return [[Value(random.gauss(0, std)) for _ in range(n_in)] for _ in range(n_out)]


def make_bias(n: int) -> list[Value]:
    return [Value(0.0) for _ in range(n)]


def init_mlp(input_dim: int, hidden_dim: int, n_layers: int, output_dim: int) -> dict[str, list]:
    """初始化深层 MLP：输入 -> [线性变换 -> ReLU] x n_layers -> 线性变换 -> 输出。"""
    params: dict[str, list] = {}
    params['w0'] = make_layer_weights(input_dim, hidden_dim)
    params['b0'] = make_bias(hidden_dim)
    for i in range(1, n_layers):
        params[f'w{i}'] = make_layer_weights(hidden_dim, hidden_dim)
        params[f'b{i}'] = make_bias(hidden_dim)
    params[f'w{n_layers}'] = make_layer_weights(hidden_dim, output_dim)
    params[f'b{n_layers}'] = make_bias(output_dim)
    return params


def get_all_params(params: dict[str, list]) -> list[Value]:
    """将所有参数展平为单个列表，供优化器更新使用。"""
    flat: list[Value] = []
    for key in sorted(params.keys()):
        for row_or_val in params[key]:
            if isinstance(row_or_val, list):
                flat.extend(row_or_val)
            else:
                flat.append(row_or_val)
    return flat


# === 层操作 ===

def linear_forward(x: list[Value], w: list[list[Value]], b: list[Value]) -> list[Value]:
    """仿射变换：y = Wx + b。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) + b[i] for i, w_row in enumerate(w)]


def relu_forward(x: list[Value]) -> list[Value]:
    return [xi.relu() for xi in x]


def apply_layer(x: list[Value], layer_idx: int, params: dict[str, list]) -> list[Value]:
    """单层前向传播：线性变换 + ReLU（输出层无 ReLU）。"""
    w = params[f'w{layer_idx}']
    b = params[f'b{layer_idx}']
    h = linear_forward(x, w, b)
    if layer_idx < N_LAYERS:
        h = relu_forward(h)
    return h


# === 损失（Loss）计算 ===

def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax：在求指数前减去最大值以防止溢出。"""
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def cross_entropy_loss(logits: list[Value], target: int) -> Value:
    """交叉熵损失：-log(softmax(logits)[target])。"""
    probs = softmax(logits)
    p = probs[target]
    clamped = max(p.data, 1e-10)
    return Value(math.log(clamped), (p,), (1.0 / clamped,)) * -1


# === 标准前向传播 ===
# 存储所有中间激活值 —— 对于 n 层网络需要 O(n) 内存。

def standard_forward(x: list[Value], params: dict[str, list]) -> list[Value]:
    """标准前向传播：为反向传播存储每一个激活值。

    每个中间结果都保留在计算图中，以便 backward() 使用。
    对于 n 层网络，我们存储 n 个激活向量。内存：O(n)。
    """
    h = x
    for i in range(N_LAYERS + 1):
        h = apply_layer(h, i, params)
    return h


# === 带检查点的前向传播 + 反向传播 ===
#
# 本脚本旨在演示的核心算法。
#
# 标准反向传播：前向传播存储所有激活值，反向传播使用它们。
#   内存：O(n)，计算量：1 次前向传播 + 1 次反向传播
#
# 带检查点的反向传播：
#   前向传播：运行所有层，但只在检查点边界保存激活值。
#   反向传播：逆序处理各分段。对于每个分段：
#     1. 从分段起点重新加载检查点激活值
#     2. 仅通过该分段重新运行前向传播（重计算）
#     3. 通过重计算的分段运行反向传播
#     4. 分段输入处的梯度成为下一个分段的种子
#   内存：O(sqrt(n))，计算量：约 2 倍（每层最多计算两次）

def run_backward_from_seeds(seeds: list[Value]) -> None:
    """从多个已设置 .grad 的种子 Value 运行反向传播。

    从所有种子收集计算图，进行拓扑排序，并传播梯度。
    用于重计算的分段，其中"输出"是一组带有注入梯度的 Value 向量。
    """
    topo: list[Value] = []
    visited: set[int] = set()

    def build_topo(v: Value) -> None:
        vid = id(v)
        if vid not in visited:
            visited.add(vid)
            for child in v._children:
                build_topo(child)
            topo.append(v)

    for s in seeds:
        build_topo(s)

    for v in reversed(topo):
        for child, lg in zip(v._children, v._local_grads):
            child.grad += lg * v.grad


def checkpointed_forward_backward(
    x: list[Value],
    target: int,
    params: dict[str, list],
) -> Value:
    """带梯度检查点的完整前向传播 + 反向传播。

    将前向传播和反向传播合并，因为检查点从根本上改变了反向传播的工作方式：
    不再遍历一个完整的连通图，而是处理独立的分段并手动在边界传播梯度。

    算法：
    1. 使用原始浮点数（无自动微分）进行前向传播以计算检查点快照
    2. 逆序处理各分段：从其检查点用自动微分重新计算每个分段，
       然后反向传播。共享权重参数上的梯度会正确累积，因为
       每个权重仅出现在一个层/分段中。
    """
    total_layers = N_LAYERS + 1

    # 分段边界。对于 11 层且 CHECKPOINT_EVERY=3：
    # [0,3), [3,6), [6,9), [9,11)
    checkpoint_ids = list(range(0, total_layers, CHECKPOINT_EVERY))
    if checkpoint_ids[-1] != total_layers:
        checkpoint_ids.append(total_layers)

    # --- 阶段 1：前向传播（原始浮点数，无自动微分） ---
    # 仅计算检查点边界处的激活值。在检查点之间，
    # 激活值被计算后立即丢弃。这就是内存节省的来源：
    # 我们存储 sqrt(n) 个快照而非 n 个。
    saved: dict[int, list[float]] = {0: [v.data for v in x]}

    h_data = saved[0][:]
    for layer_i in range(total_layers):
        w = params[f'w{layer_i}']
        b = params[f'b{layer_i}']
        n_out = len(w)
        n_in = len(w[0])
        h_new = [0.0] * n_out
        for r in range(n_out):
            s = b[r].data
            for c in range(n_in):
                s += w[r][c].data * h_data[c]
            if layer_i < N_LAYERS:
                s = max(0.0, s)
            h_new[r] = s
        h_data = h_new
        if (layer_i + 1) in checkpoint_ids:
            saved[layer_i + 1] = list(h_data)

    # --- 阶段 2：逐分段反向传播 ---
    # 逆序处理各分段。对于每个分段：
    # 1. 从检查点创建新的叶子 Value（无图历史）
    # 2. 通过该分段用自动微分重新运行前向传播
    # 3. 最后一个分段：计算损失 + 从标量反向传播
    #    较早的分段：从下一个分段注入梯度，从种子反向传播
    # 4. 读取输入叶子上的梯度 -> 传递到前一个分段
    #
    # 权重参数在所有分段间共享。每个分段的反向传播
    # 将梯度累积到相同的参数 Value 对象上。这是正确的，
    # 因为每个权重仅在一个层/分段中使用。

    n_segments = len(checkpoint_ids) - 1
    grad_at_boundary: list[float] = []
    loss_data = 0.0

    for seg_idx in range(n_segments - 1, -1, -1):
        seg_start = checkpoint_ids[seg_idx]
        seg_end = checkpoint_ids[seg_idx + 1]

        # 从检查点快照创建新的叶子 Value
        seg_input = [Value(v) for v in saved[seg_start]]

        # 用自动微分追踪重新计算该分段
        h = seg_input
        for layer_i in range(seg_start, seg_end):
            h = apply_layer(h, layer_i, params)

        if seg_idx == n_segments - 1:
            # 最后一个分段：h 包含最终 logits。计算损失 + 反向传播。
            loss = cross_entropy_loss(h, target)
            loss.backward()
            loss_data = loss.data
        else:
            # 从下一个分段注入梯度并反向传播
            for hi, g in zip(h, grad_at_boundary):
                hi.grad = g
            run_backward_from_seeds(h)

        # 将梯度传递到前一个分段
        grad_at_boundary = [v.grad for v in seg_input]

    return Value(loss_data)


# === 训练函数 ===

def train_standard(
    raw_xs: list[list[float]],
    ys: list[int],
    params: dict[str, list],
    n_steps: int,
) -> tuple[list[float], float]:
    """使用标准反向传播进行训练。返回 (loss_history, elapsed_time)。"""
    all_params = get_all_params(params)
    loss_history: list[float] = []

    t0 = time.time()
    for step in range(n_steps):
        idx = step % len(raw_xs)
        for p in all_params:
            p.grad = 0.0

        x = [Value(raw_xs[idx][0]), Value(raw_xs[idx][1])]
        logits = standard_forward(x, params)
        loss = cross_entropy_loss(logits, ys[idx])
        loss.backward()

        for p in all_params:
            p.data -= LEARNING_RATE * p.grad

        loss_history.append(loss.data)
        if (step + 1) % 20 == 0 or step == 0:
            print(f"  [标准方法]   步骤 {step + 1:>3}/{n_steps} | 损失: {loss.data:.4f}")

    return loss_history, time.time() - t0


def train_checkpointed(
    raw_xs: list[list[float]],
    ys: list[int],
    params: dict[str, list],
    n_steps: int,
) -> tuple[list[float], float]:
    """使用带检查点的反向传播进行训练。返回 (loss_history, elapsed_time)。"""
    all_params = get_all_params(params)
    loss_history: list[float] = []

    t0 = time.time()
    for step in range(n_steps):
        idx = step % len(raw_xs)
        for p in all_params:
            p.grad = 0.0

        x = [Value(raw_xs[idx][0]), Value(raw_xs[idx][1])]
        loss = checkpointed_forward_backward(x, ys[idx], params)

        for p in all_params:
            p.data -= LEARNING_RATE * p.grad

        loss_history.append(loss.data)
        if (step + 1) % 20 == 0 or step == 0:
            print(f"  [检查点]     步骤 {step + 1:>3}/{n_steps} | 损失: {loss.data:.4f}")

    return loss_history, time.time() - t0


# === 梯度验证 ===

def verify_gradients(raw_x: list[float], target: int) -> tuple[float, bool]:
    """验证标准方法和检查点方法产生相同的梯度。

    两种方法计算的都是精确梯度（无近似），因此必须
    在浮点精度内匹配。任何差异都意味着存在 bug。
    """
    random.seed(99)
    params_std = init_mlp(2, HIDDEN_DIM, N_LAYERS, N_CLASSES)
    random.seed(99)
    params_ckpt = init_mlp(2, HIDDEN_DIM, N_LAYERS, N_CLASSES)

    all_std = get_all_params(params_std)
    all_ckpt = get_all_params(params_ckpt)

    # 标准方法
    for p in all_std:
        p.grad = 0.0
    x_std = [Value(raw_x[0]), Value(raw_x[1])]
    logits_std = standard_forward(x_std, params_std)
    loss_std = cross_entropy_loss(logits_std, target)
    loss_std.backward()

    # 检查点方法
    for p in all_ckpt:
        p.grad = 0.0
    x_ckpt = [Value(raw_x[0]), Value(raw_x[1])]
    _ = checkpointed_forward_backward(x_ckpt, target, params_ckpt)

    max_diff = 0.0
    for p_s, p_c in zip(all_std, all_ckpt):
        diff = abs(p_s.grad - p_c.grad)
        if diff > max_diff:
            max_diff = diff

    return max_diff, max_diff < 1e-6


# === 内存统计 ===

def measure_memory(raw_x: list[float], target: int, method: str) -> int:
    """统计一次前向+反向传播过程中创建的 Value 对象数量。"""
    random.seed(42)
    params = init_mlp(2, HIDDEN_DIM, N_LAYERS, N_CLASSES)
    for p in get_all_params(params):
        p.grad = 0.0

    reset_value_count()
    if method == "standard":
        x = [Value(raw_x[0]), Value(raw_x[1])]
        logits = standard_forward(x, params)
        loss = cross_entropy_loss(logits, target)
        loss.backward()
    else:
        x = [Value(raw_x[0]), Value(raw_x[1])]
        _ = checkpointed_forward_backward(x, target, params)
    return get_value_count()


# === 主程序 ===

if __name__ == "__main__":
    print("=" * 65)
    print("梯度检查点（Gradient Checkpointing）：以计算换内存")
    print("=" * 65)
    print(f"\n网络：{N_LAYERS} 层 MLP，hidden_dim={HIDDEN_DIM}")
    print(f"数据集：{N_SAMPLES} 个点，{N_CLASSES} 个同心环")
    print(f"检查点间隔：每 {CHECKPOINT_EVERY} 层")

    n_checkpoints = len(range(0, N_LAYERS + 1, CHECKPOINT_EVERY))
    print(f"存储的激活值：{n_checkpoints}（共 {N_LAYERS + 1} 个）")
    print(f"理论内存比率：约为标准方法的 {n_checkpoints / (N_LAYERS + 1):.0%}\n")

    raw_xs, raw_ys = make_rings(N_SAMPLES, N_CLASSES)

    # --- 阶段 1：梯度正确性 ---
    print("-" * 65)
    print("阶段 1：梯度正确性验证")
    print("-" * 65)

    n_verify = 5
    all_match = True
    for i in range(n_verify):
        max_diff, match = verify_gradients(raw_xs[i], raw_ys[i])
        status = "通过" if match else "失败"
        print(f"  样本 {i}：最大梯度差异 = {max_diff:.2e} [{status}]")
        if not match:
            all_match = False

    print(f"\n  结果：{'所有梯度匹配' if all_match else '检测到梯度不匹配'}")

    # --- 阶段 2：内存测量 ---
    print(f"\n{'-' * 65}")
    print("阶段 2：内存测量（创建的 Value 对象数）")
    print("-" * 65)

    mem_std = measure_memory(raw_xs[0], raw_ys[0], "standard")
    mem_ckpt = measure_memory(raw_xs[0], raw_ys[0], "checkpointed")

    print(f"\n  标准方法：     {mem_std:>6} 个 Value 对象")
    print(f"  检查点方法：   {mem_ckpt:>6} 个 Value 对象")
    # 路标：检查点方法创建了更多的总对象（重计算会分配新的 Value），
    # 但同时存活的对象更少。在使用张量内存管理的真实框架中，
    # 峰值驻留内存降低到 O(sqrt(n))。我们的计数器测量的是
    # 总分配数而非峰值驻留量——梯度正确性测试才是验证该技术的关键。

    # --- 阶段 3：训练对比 ---
    print(f"\n{'-' * 65}")
    print("阶段 3：训练对比")
    print("-" * 65)

    print("\n  --- 标准反向传播 ---")
    random.seed(42)
    params_std = init_mlp(2, HIDDEN_DIM, N_LAYERS, N_CLASSES)
    std_losses, std_time = train_standard(raw_xs, raw_ys, params_std, NUM_STEPS)

    print("\n  --- 带检查点的反向传播 ---")
    random.seed(42)
    params_ckpt = init_mlp(2, HIDDEN_DIM, N_LAYERS, N_CLASSES)
    ckpt_losses, ckpt_time = train_checkpointed(raw_xs, raw_ys, params_ckpt, NUM_STEPS)

    # --- 结果 ---
    print(f"\n{'=' * 65}")
    print("结果")
    print("=" * 65)

    print(f"\n  {'指标':<30} {'标准方法':>12} {'检查点方法':>14}")
    print(f"  {'-' * 56}")
    print(f"  {'最终损失':<30} {std_losses[-1]:>12.4f} {ckpt_losses[-1]:>14.4f}")
    print(f"  {'训练时间（秒）':<30} {std_time:>12.2f} {ckpt_time:>14.2f}")
    if std_time > 0:
        print(f"  {'计算开销':<30} {'1.00x':>12} {ckpt_time / std_time:>13.2f}x")
    print(f"  {'创建的 Value 数（前向+反向）':<30} {mem_std:>12,} {mem_ckpt:>14,}")
    print(f"  {'检查点间隔':<30} {'无':>12} {'每 ' + str(CHECKPOINT_EVERY) + ' 层':>14}")
    print(f"  {'存储的激活值':<30} {N_LAYERS + 1:>12} {n_checkpoints:>14}")
    print(f"  {'梯度匹配':<30} {'无':>12} {'是' if all_match else '否':>14}")

    print(f"""
  核心洞察：
  梯度检查点将峰值内存从 O(n) 降低到 O(sqrt(n))，
  代价是约 2 倍计算量（每个分段多一次前向传播）。

  对于 96 层 Transformer（GPT-3 规模）：
  - 标准方法：     96 个激活张量驻留在 GPU 内存中
  - 检查点方法：   约 10 个激活张量（每 10 层设置检查点）
  - 使得训练原本会超出 GPU 内存的模型成为可能

  本脚本用 {N_LAYERS} 层 MLP 演示了该机制。
  PyTorch: torch.utils.checkpoint.checkpoint()
  JAX: jax.checkpoint（原名 jax.remat）
""")
