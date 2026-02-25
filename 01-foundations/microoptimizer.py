"""
为什么 Adam 能收敛而 SGD 停滞——动量（Momentum）、自适应学习率（Learning Rate）
和损失景观的几何结构，正面对比演示。
"""
# 参考文献：Adam 优化器来自 Kingma & Ba (2015)。本脚本使用 SGD、Momentum、RMSProp
# 和 Adam 训练相同的字符二元模型，展示为什么自适应方法占据主导地位。
# 扩展：学习率预热 + 余弦衰减 (Loshchilov & Hutter, 2016)。

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构——故意简单，以便优化器差异清晰可见
N_EMBD = 8           # 嵌入（Embedding）维度（小以保持标量自动求导可处理）
VOCAB_SIZE = 0       # 加载数据后设置（唯一字符数 + BOS）

# 训练参数——所有优化器运行共享
NUM_STEPS = 300      # 每个优化器的训练迭代次数
BATCH_SIZE = 4       # 每步采样的名字数——小是因为标量自动求导为每个 Value
                     # 操作构建完整计算图；batch_size=4 约 5 个二元组/名字
                     # 约 20 次前向传播/步，每次创建数千个 Value 节点。
                     # 更大的批次代价过高。

# 各优化器特定超参数
SGD_LR = 0.05              # SGD 需要更大的学习率才能取得进展
MOMENTUM_LR = 0.05         # 动量累积速度，所以较小的 lr 更稳定
MOMENTUM_BETA = 0.9        # 速度的指数衰减率（标准选择）
RMSPROP_LR = 0.01          # 自适应 lr 意味着可以从较小值开始
RMSPROP_BETA = 0.99        # 平方梯度平均的衰减率
RMSPROP_EPS = 1e-8         # 防止分母中除以零
ADAM_LR = 0.01             # Adam 的偏置校正允许适中的 lr
ADAM_BETA1 = 0.9           # 一阶矩衰减（动量分量）
ADAM_BETA2 = 0.999         # 二阶矩衰减（RMSProp 分量）
ADAM_EPS = 1e-8            # 分母中的数值稳定性

# 路标：这些超参数是为此特定问题规模调优的。在生产中，
# Adam(lr=3e-4, beta1=0.9, beta2=0.999) 是大多数深度学习的标准起点。

# 扩展参数——预热 + 余弦衰减应用于 Adam
WARMUP_STEPS = 20          # 在这么多步内将 lr 从 0 线性增加到峰值
COSINE_LR = 0.01           # 预热后的峰值学习率

# 数据参数
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"


# === 数据加载 ===

def load_data(url: str, filename: str) -> list[str]:
    """下载并解析训练语料库。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)

    with open(filename, "r") as f:
        docs = [line.strip() for line in f if line.strip()]

    return docs


# === 标量自动求导引擎 ===

class Value:
    """带有反向模式自动微分的标量值。

    通过 ._children 和 ._local_grads 跟踪计算历史，利用链式法则进行梯度（Gradient）
    计算。每次前向操作存储其局部导数（dout/dinput）作为闭包，然后 backward() 按反向
    拓扑序遍历计算图，累积梯度。
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data: float, children: tuple = (), local_grads: tuple = ()):
        self.data = data
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        # d(a+b)/da = 1, d(a+b)/db = 1
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        # d(a*b)/da = b, d(a*b)/db = a
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, exponent):
        # d(x^n)/dx = n * x^(n-1)
        return Value(self.data ** exponent, (self,), (exponent * self.data ** (exponent - 1),))

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)

    def exp(self):
        # d(e^x)/dx = e^x
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self):
        # d(log(x))/dx = 1/x
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def backward(self):
        """通过反向模式自动微分计算梯度。

        构建计算图的拓扑排序，然后使用链式法则反向传播梯度。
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

        build_topo(self)

        # 种子：损失对自身的梯度为 1
        self.grad = 1.0

        # 反向拓扑序：梯度从输出向输入方向流动
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                # 链式法则：dLoss/dchild += dLoss/dv * dv/dchild
                child.grad += local_grad * v.grad


# === 二元模型 ===
# 字符二元模型根据当前字符预测下一个字符。
# 架构：embed(char) -> linear -> softmax -> 下一个字符分布。
# 这故意很简单——优化器比较才是重点，而不是模型复杂度。
# 所有四个优化器训练完全相同的架构。

def make_params(vocab_size: int, embd_dim: int) -> list[list[Value]]:
    """初始化模型参数（Parameter）：嵌入矩阵 [vocab_size, embd_dim] 和
    输出投影矩阵 [vocab_size, embd_dim]。

    返回扁平结构：[embedding_matrix, projection_matrix]，其中每个
    是行列表，每行是 Value 标量的列表。

    权重初始化使用按 1/sqrt(embd_dim) 缩放的高斯噪声——
    Xavier/Glorot 启发式方法，保持各层激活值方差大致不变。
    对于更深模型的梯度流至关重要，在这里有助于各优化器运行的一致起始条件。
    """
    std = 1.0 / math.sqrt(embd_dim)
    embedding = [[Value(random.gauss(0, std)) for _ in range(embd_dim)]
                 for _ in range(vocab_size)]
    projection = [[Value(random.gauss(0, std)) for _ in range(embd_dim)]
                  for _ in range(vocab_size)]
    return [embedding, projection]


def clone_params(params: list[list[list[Value]]]) -> list[list[list[Value]]]:
    """深拷贝模型参数，使每个优化器从相同的权重开始。

    不克隆的话，所有优化器会共享相同的 Value 对象，意味着一个优化器的
    梯度更新会破坏另一个优化器的起始点。
    """
    return [
        [[Value(v.data) for v in row] for row in matrix]
        for matrix in params
    ]


def flatten_params(params: list[list[list[Value]]]) -> list[Value]:
    """将嵌套的参数结构展平为单个列表，供优化器使用。"""
    return [v for matrix in params for row in matrix for v in row]


def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax：将 logits 转换为概率。

    在 exp() 前减去 max(logits) 以防止溢出。没有这个，
    大的 logits 会导致 exp() 返回 inf，破坏计算。
    数学：softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
    """
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def safe_log(prob: Value) -> Value:
    """裁剪对数以防止 log(0) = -inf。

    保留 prob 作为子节点以便梯度通过计算图回传。
    d(log(x))/dx = 1/x，在裁剪值处求值以保证稳定性。
    """
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


def bigram_loss(params: list[list[list[Value]]], data: list[list[int]]) -> Value:
    """计算一个小批量的分词名字上的交叉熵损失（Loss）。

    对于每对连续字符（上下文 -> 目标），模型：
    1. 查找上下文字符的嵌入向量
    2. 通过与投影矩阵的点积将其投影到词汇表大小的 logits
    3. 应用 Softmax 得到概率分布
    4. 计算 -log(p(target)) 作为这对字符的损失

    总损失在批次中所有二元组上取平均，使其对批大小和序列长度
    具有尺度不变性。
    """
    embedding, projection = params
    total_loss = Value(0.0)
    count = 0

    for token_seq in data:
        for i in range(len(token_seq) - 1):
            context = token_seq[i]
            target = token_seq[i + 1]

            # 前向传播：嵌入 -> 投影 -> softmax -> 损失
            emb = embedding[context]
            # Logits：每个输出神经元计算 dot(projection_row, embedding)
            logits = [sum(projection[j][k] * emb[k] for k in range(len(emb)))
                      for j in range(len(projection))]
            probs = softmax(logits)

            # 这个二元组的交叉熵损失：-log(p(target))
            total_loss = total_loss + (-safe_log(probs[target]))
            count += 1

    # 对所有二元组取平均——确保损失在不同批大小间可比较
    return total_loss / count


# === 优化器实现 ===
# 每个优化器采用相同的接口：Value 参数列表及其梯度。
# 关键洞见是它们都使用相同的梯度信息计算参数更新，
# 但以不同方式累积和缩放梯度。

def step_sgd(
    param_list: list[Value],
    learning_rate: float,
    state: dict,
) -> None:
    """原始随机梯度下降（SGD）。

    更新规则：theta = theta - lr * grad_L

    最简单的优化器：将每个参数沿其梯度的反方向移动，按学习率缩放。
    没有对过去梯度的记忆。

    问题：所有参数获得相同的学习率，不管梯度历史如何。
    梯度一直很大的参数可能过冲，而梯度小的参数几乎不动。
    同时，SGD 会困在鞍点，因为它没有动量来穿过平坦区域。
    """
    for param in param_list:
        param.data -= learning_rate * param.grad
        param.grad = 0.0


def step_momentum(
    param_list: list[Value],
    learning_rate: float,
    state: dict,
) -> None:
    """带动量的 SGD——添加一个累积过去梯度的速度项。

    更新规则：
        v = beta*v + grad_L        （累积速度）
        theta = theta - lr * v     （使用速度更新参数）

    动量就像球滚下山坡：在梯度方向一致的方向上加速，
    在梯度交替正负的方向上阻尼振荡。beta 控制过去梯度对当前步的影响程度。
    beta=0.9 时，有效窗口约为过去 10 个梯度 (1/(1-beta))。

    这有助于逃离鞍点和原始 SGD 停滞的浅局部极小值。
    """
    if 'velocity' not in state:
        state['velocity'] = [0.0] * len(param_list)

    velocity = state['velocity']
    for i, param in enumerate(param_list):
        # v = beta*v + grad_L
        velocity[i] = MOMENTUM_BETA * velocity[i] + param.grad
        # theta = theta - lr * v
        param.data -= learning_rate * velocity[i]
        param.grad = 0.0


def step_rmsprop(
    param_list: list[Value],
    learning_rate: float,
    state: dict,
) -> None:
    """RMSProp——使用平方梯度历史为每个参数自适应调整学习率。

    更新规则：
        s = beta*s + (1-beta)*grad_L^2    （平方梯度的滑动平均）
        theta = theta - lr * grad_L/sqrt(s+eps)  （按梯度历史的逆 RMS 缩放更新）

    关键洞见：除以 sqrt(s) 将每个参数的更新按其梯度的典型幅度进行归一化。
    历史梯度大的参数获得较小的有效学习率（防止过冲），而梯度小的参数获得
    较大的有效学习率（加速学习）。

    路标：RMSProp 由 Hinton 在一个未发表的讲座中提出。它通过使用指数移动
    平均而非累积求和来修复 AdaGrad 学习率单调递减的问题。
    """
    if 'sq_avg' not in state:
        state['sq_avg'] = [0.0] * len(param_list)

    sq_avg = state['sq_avg']
    for i, param in enumerate(param_list):
        # s = beta*s + (1-beta)*grad_L^2
        sq_avg[i] = RMSPROP_BETA * sq_avg[i] + (1 - RMSPROP_BETA) * param.grad ** 2
        # theta = theta - lr * grad_L / sqrt(s + eps)
        param.data -= learning_rate * param.grad / (math.sqrt(sq_avg[i]) + RMSPROP_EPS)
        param.grad = 0.0


def step_adam(
    param_list: list[Value],
    learning_rate: float,
    state: dict,
) -> None:
    """Adam——结合动量（一阶矩）和 RMSProp（二阶矩）并加入偏置校正。

    更新规则：
        m = beta1*m + (1-beta1)*grad_L       （一阶矩：梯度的动量/均值）
        v = beta2*v + (1-beta2)*grad_L^2     （二阶矩：梯度的无中心方差）
        m_hat = m / (1-beta1^t)              （一阶矩的偏置校正）
        v_hat = v / (1-beta2^t)              （二阶矩的偏置校正）
        theta = theta - lr * m_hat / sqrt(v_hat + eps)  （参数更新）

    为什么偏置校正重要：m 和 v 初始化为 0。在早期步骤中，它们偏向零，
    因为指数移动平均还没有时间"预热"。没有校正，早期更新会太小（m 约 0）
    或判断失误（v 约 0）。校正因子 1/(1-beta^t) 进行补偿——
    当 t 小时它很大，随着 t 增长趋近于 1。

    Adam 在实践中的主导地位来自两全其美的结合：
    动量提供去噪的梯度方向，而自适应缩放提供逐参数的步长。
    """
    if 'step_count' not in state:
        state['step_count'] = 0
        state['m'] = [0.0] * len(param_list)
        state['v'] = [0.0] * len(param_list)

    state['step_count'] += 1
    t = state['step_count']
    m_state = state['m']
    v_state = state['v']

    for i, param in enumerate(param_list):
        # m = beta1*m + (1-beta1)*grad_L
        m_state[i] = ADAM_BETA1 * m_state[i] + (1 - ADAM_BETA1) * param.grad
        # v = beta2*v + (1-beta2)*grad_L^2
        v_state[i] = ADAM_BETA2 * v_state[i] + (1 - ADAM_BETA2) * param.grad ** 2

        # 偏置校正：除以 (1 - beta^t)
        m_hat = m_state[i] / (1 - ADAM_BETA1 ** t)
        v_hat = v_state[i] / (1 - ADAM_BETA2 ** t)

        # theta = theta - lr * m_hat / sqrt(v_hat + eps)
        param.data -= learning_rate * m_hat / (math.sqrt(v_hat) + ADAM_EPS)
        param.grad = 0.0


# === 训练循环 ===
# 使用每个优化器独立训练相同的二元模型架构。
# 每次运行从相同的初始权重开始（通过 clone_params），因此收敛的差异
# 完全归因于优化器，而非初始化的运气。

def train_optimizer(
    optimizer_name: str,
    step_fn,
    learning_rate: float,
    params: list[list[list[Value]]],
    batches: list[list[list[int]]],
    num_steps: int,
    lr_schedule_fn=None,
) -> tuple[list[float], float]:
    """使用特定优化器训练二元模型并返回损失历史。

    参数：
        optimizer_name: 用于日志的显示名称
        step_fn: 优化器步进函数 (step_sgd, step_momentum 等)
        learning_rate: 基础学习率
        params: 模型参数 [embedding, projection]
        batches: 预生成的分词名字小批量
        num_steps: 训练迭代次数
        lr_schedule_fn: 可选的函数 (step, num_steps) -> lr 乘数

    返回：
        (loss_history, elapsed_seconds)
    """
    param_list = flatten_params(params)
    state: dict = {}
    loss_history: list[float] = []

    start_time = time.time()

    for step in range(num_steps):
        batch = batches[step % len(batches)]

        # 计算损失和梯度
        loss = bigram_loss(params, batch)
        loss.backward()

        # 确定有效学习率（带可选调度）
        effective_lr = learning_rate
        if lr_schedule_fn is not None:
            effective_lr = lr_schedule_fn(step, num_steps)

        # 应用优化器步进
        step_fn(param_list, effective_lr, state)

        loss_history.append(loss.data)

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  [{optimizer_name:>20s}] 步骤 {step + 1:>4}/{num_steps} | "
                  f"损失: {loss.data:.4f} | lr: {effective_lr:.6f}")

    elapsed = time.time() - start_time
    return loss_history, elapsed


# === 扩展：学习率调度 ===
# 预热 + 余弦衰减是现代深度学习的标准调度（GPT、LLaMA、BERT 都使用其变体）。
# 直觉：
#
# 预热阶段（前 N 步）：将 lr 从 0 线性增加到峰值。训练早期，损失景观混乱，
# 梯度不可靠。大学习率导致发散。预热让优化器在提交大步之前先"探索"景观。
#
# 余弦衰减阶段（剩余步数）：按余弦曲线将 lr 从峰值平滑退火到 0。
# 随着模型收敛（Convergence），损失景观曲率变大（极小值附近曲率更高）。
# 较小的学习率防止越过极小值的狭窄谷底。
#
# 数学：
#   if step < warmup_steps:
#       lr = peak_lr * step / warmup_steps                （线性预热）
#   else:
#       progress = (step - warmup_steps) / (total - warmup_steps)
#       lr = peak_lr * 0.5 * (1 + cos(pi * progress))    （余弦衰减）

def cosine_schedule(step: int, num_steps: int) -> float:
    """计算带线性预热和余弦衰减的学习率。

    返回实际学习率（不是乘数），匹配 Adam 期望的 lr 范围。
    """
    if step < WARMUP_STEPS:
        # 线性预热：lr 在 WARMUP_STEPS 内从 0 增长到 COSINE_LR
        return COSINE_LR * (step + 1) / WARMUP_STEPS
    else:
        # 余弦衰减：lr 按余弦曲线从 COSINE_LR 下降到 0
        progress = (step - WARMUP_STEPS) / max(1, num_steps - WARMUP_STEPS)
        return COSINE_LR * 0.5 * (1 + math.cos(math.pi * progress))


# === 比较与结果 ===

if __name__ == "__main__":
    # -- 加载并准备数据 --
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)

    # 从唯一字符构建词汇表
    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1

    print(f"已加载 {len(docs)} 个名字")
    print(f"词汇表：{VOCAB_SIZE} 个 token（{len(unique_chars)} 个字符 + BOS）\n")

    # 对所有名字进行分词：[BOS, char_0, char_1, ..., char_n, BOS]
    tokenized = [[BOS] + [unique_chars.index(ch) for ch in name] + [BOS] for name in docs]

    # 预生成小批量，使所有优化器看到相同顺序的相同数据。
    # 这消除了数据顺序作为混淆因素——任何性能差异完全归因于优化器。
    num_batches = (NUM_STEPS // 1) + 1
    batches: list[list[list[int]]] = []
    for b in range(num_batches):
        start = (b * BATCH_SIZE) % len(tokenized)
        batch = [tokenized[(start + j) % len(tokenized)] for j in range(BATCH_SIZE)]
        batches.append(batch)

    # 初始化基础模型参数（通过克隆共享起始点）
    random.seed(42)  # 重置种子使权重初始化一致
    base_params = make_params(VOCAB_SIZE, N_EMBD)

    param_count = sum(len(row) for matrix in base_params for row in matrix)
    print(f"模型参数量：{param_count:,}")
    print(f"训练：{NUM_STEPS} 步，批大小（Batch Size） {BATCH_SIZE}\n")

    # -- 用每个优化器训练 --
    optimizers = [
        ("SGD",             step_sgd,      SGD_LR,      None),
        ("SGD + Momentum",  step_momentum, MOMENTUM_LR, None),
        ("RMSProp",         step_rmsprop,  RMSPROP_LR,  None),
        ("Adam",            step_adam,      ADAM_LR,     None),
        ("Adam + Schedule", step_adam,      COSINE_LR,   cosine_schedule),
    ]

    results: list[tuple[str, list[float], float]] = []

    for name, step_fn, lr, schedule_fn in optimizers:
        print(f"--- {name} (lr={lr}) ---")

        # 克隆参数使此优化器从相同权重开始
        random.seed(42)  # 确保训练中的随机性受控
        params_copy = clone_params(base_params)

        loss_history, elapsed = train_optimizer(
            name, step_fn, lr, params_copy, batches, NUM_STEPS,
            lr_schedule_fn=schedule_fn,
        )
        results.append((name, loss_history, elapsed))
        print(f"  最终损失: {loss_history[-1]:.4f} | 耗时: {elapsed:.1f}s\n")

    # -- 比较表格 --
    # 找到每个优化器首次降至损失阈值以下的步数。
    # 这衡量收敛速度：步数越少 = 收敛越快。
    loss_threshold = 3.0

    print("=" * 76)
    print(f"{'优化器':<20s} {'最终损失':>12s} {'步数达到 <' + str(loss_threshold):>16s} "
          f"{'耗时 (s)':>10s} {'最佳损失':>12s}")
    print("-" * 76)

    for name, loss_history, elapsed in results:
        final_loss = loss_history[-1]
        best_loss = min(loss_history)

        # 找到首次低于阈值的步数
        steps_to_threshold = "未达到"
        for step_idx, loss_val in enumerate(loss_history):
            if loss_val < loss_threshold:
                steps_to_threshold = str(step_idx + 1)
                break

        print(f"{name:<20s} {final_loss:>12.4f} {steps_to_threshold:>16s} "
              f"{elapsed:>10.1f} {best_loss:>12.4f}")

    print("=" * 76)

    # -- 关键观察 --
    print("\n关键观察：")
    print("  - SGD 收敛慢，可能停滞在较高的损失平台")
    print("  - 动量通过累积梯度方向加速收敛")
    print("  - RMSProp 自适应逐参数学习率，处理不均匀的梯度尺度")
    print("  - Adam 结合两者的优势，并通过偏置校正保证训练早期的稳定性")
    print("  - 学习率调度（预热 + 余弦衰减）进一步改善 Adam 的收敛")

    # -- 推理：使用最佳模型（Adam + Schedule）生成名字 --
    # 使用最后训练的模型（Adam + Schedule）进行生成
    print("\n--- 使用 Adam + Schedule 模型生成名字 ---\n")

    # 重新训练 Adam + Schedule 以获取其最终参数（因为我们需要实际参数）
    random.seed(42)
    best_params = clone_params(base_params)
    best_param_list = flatten_params(best_params)
    adam_state: dict = {}

    for step in range(NUM_STEPS):
        batch = batches[step % len(batches)]
        loss = bigram_loss(best_params, batch)
        loss.backward()
        lr_val = cosine_schedule(step, NUM_STEPS)
        step_adam(best_param_list, lr_val, adam_state)

    # 通过自回归采样生成 10 个名字
    embedding, projection = best_params
    temperature = 0.8

    for sample_idx in range(10):
        token_id = BOS
        generated: list[str] = []

        for _ in range(20):  # 最大名字长度
            # 前向传播：嵌入 -> 投影 -> softmax
            emb = embedding[token_id]
            logits_data = [
                sum(projection[j][k].data * emb[k].data for k in range(N_EMBD))
                for j in range(VOCAB_SIZE)
            ]

            # 温度缩放的 softmax（仅前向，推理不需要自动求导）
            max_logit = max(logits_data)
            exp_vals = [math.exp((v - max_logit) / temperature) for v in logits_data]
            total = sum(exp_vals)
            probs = [e / total for e in exp_vals]

            # 采样下一个 token
            token_id = random.choices(range(VOCAB_SIZE), weights=probs)[0]

            if token_id == BOS:
                break
            generated.append(unique_chars[token_id])

        print(f"  {sample_idx + 1:>2}. {''.join(generated)}")
