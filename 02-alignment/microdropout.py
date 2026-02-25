"""
为什么在训练（Training）中随机销毁神经元能防止过拟合（Overfitting）——Dropout（随机失活）、
权重衰减和早停作为互补策略。
"""
# 参考文献：Srivastava et al., "Dropout: A Simple Way to Prevent Neural Networks from
# Overfitting" (2014)。核心洞察：通过在训练中随机将激活值置零，
# 单个神经元无法独自记忆模式。这迫使网络将知识分布到许多神经元上，
# 从而产生一个泛化而非死记硬背的模型。

from __future__ import annotations

import math
import os
import random
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构——相对于数据刻意做大，使其能够过拟合（Overfitting）。
# 一个无法过拟合的模型无法展示正则化（Regularization）的效果。
N_EMBD = 16          # 嵌入（Embedding）维度
N_HIDDEN = 64        # 隐藏层大小（4倍嵌入维度 = 大量冗余容量）
CONTEXT_SIZE = 3     # 作为输入使用的前序字符数量

# 训练参数
LEARNING_RATE = 0.1
NUM_STEPS = 2000      # 足够多的步数让无正则化模型记住数据
MAX_NAMES = 50        # 极小子集——在过剩模型容量下迫使过拟合

# 正则化超参数
DROPOUT_P = 0.3       # 每个隐藏激活值被置零的概率
WEIGHT_DECAY = 0.001  # L2 惩罚系数（lambda）

# 早停
EARLY_STOP_PATIENCE = 5   # 验证损失连续上升的检查次数，达到后停止训练
EVAL_INTERVAL = 200       # 每隔多少步检查一次验证损失

# 数据参数
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 路标：27个词汇字符下约5,300个参数（Parameter），但只有50个名字（约300个样本）。
# 这严重过大——每个训练样本对应近18个参数。生产级字符模型使用更大的架构
# 配合更多数据，过拟合不会如此极端。这里过剩的容量确保了过拟合的发生，
# 使我们能清晰地度量正则化效果。标量自动微分限制了模型规模；生产系统使用
# 张量级运算（PyTorch、JAX），速度快1000倍。


# === 数据加载与划分 ===

def load_data(url: str, filename: str) -> list[str]:
    """下载并解析训练语料。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)

    with open(filename, "r") as f:
        names = [line.strip() for line in f if line.strip()]

    return names


def build_dataset(
    names: list[str],
    stoi: dict[str, int],
    context_size: int,
) -> tuple[list[list[int]], list[int]]:
    """使用滑动窗口从名字中构建（上下文, 目标）对。

    每个训练样本是一个固定大小的字符索引上下文窗口，后跟目标字符索引。
    名字用 '.'（边界 Token）填充，使模型学习名字的起止。

    context_size=3 的示例："emma" -> [(..., ..., .), e], [(..., ., e), m], ...
    """
    xs: list[list[int]] = []
    ys: list[int] = []
    for name in names:
        padded = ['.'] * context_size + list(name) + ['.']
        for i in range(len(padded) - context_size):
            context = [stoi[ch] for ch in padded[i : i + context_size]]
            target = stoi[padded[i + context_size]]
            xs.append(context)
            ys.append(target)
    return xs, ys


# === 标量自动微分引擎 ===

class Value:
    """带有反向模式自动微分的标量值。

    通过 ._children 和 ._local_grads 跟踪计算历史，利用链式法则实现
    梯度（Gradient）计算。每个前向运算存储其局部导数（dout/dinput）作为闭包，
    然后 backward() 按反向拓扑序回放计算图，累积梯度。
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data: float, children: tuple = (), local_grads: tuple = ()):
        self.data = float(data)
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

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

    def tanh(self) -> Value:
        # d(tanh(x))/dx = 1 - tanh(x)^2
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t ** 2,))

    def exp(self) -> Value:
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self) -> Value:
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def relu(self) -> Value:
        # d(relu(x))/dx = 1 if x > 0 else 0
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def backward(self) -> None:
        """通过计算图的拓扑排序进行反向模式自动微分。"""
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
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


def safe_log(prob: Value) -> Value:
    """截断的 log，防止 log(0) = -inf 破坏梯度。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === 模型定义 ===

# 架构：带一个隐藏层的字符级 MLP。
# 输入：CONTEXT_SIZE 个字符索引 -> 拼接嵌入向量 -> 隐藏层 -> 输出 logits。
# 这本质上是 Bengio et al. (2003) 的神经语言模型，足够简单以至于能快速过拟合，
# 但又足够复杂使得正则化能产生可测量的差异。

def make_matrix(nrows: int, ncols: int, std: float = 0.1) -> list[list[Value]]:
    """用高斯噪声初始化权重（Weight）矩阵。"""
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def init_model(vocab_size: int) -> dict[str, list[list[Value]]]:
    """初始化模型参数：嵌入层、隐藏层、输出层。"""
    params: dict[str, list[list[Value]]] = {}

    # 字符嵌入：[vocab_size, n_embd]
    params['emb'] = make_matrix(vocab_size, N_EMBD)

    # 隐藏层：[n_hidden, context_size * n_embd]
    # 以拼接的上下文嵌入作为输入。
    params['w1'] = make_matrix(N_HIDDEN, CONTEXT_SIZE * N_EMBD)
    params['b1'] = make_matrix(1, N_HIDDEN)

    # 输出层：[vocab_size, n_hidden]
    # 将隐藏激活投影到词汇表上的 logits。
    params['w2'] = make_matrix(vocab_size, N_HIDDEN)
    params['b2'] = make_matrix(1, vocab_size)

    return params


def get_all_params(params: dict[str, list[list[Value]]]) -> list[Value]:
    """将所有参数矩阵展平为单个列表，供优化器（Optimizer）访问。"""
    return [p for matrix in params.values() for row in matrix for p in row]


# === 正则化实现 ===

def apply_dropout(
    activations: list[Value],
    drop_prob: float,
    training: bool,
) -> list[Value]:
    """对某一层的激活值应用反向 Dropout（随机失活）。

    训练时：以 drop_prob 的概率随机将每个激活值置零，
    然后将存活的激活值乘以 1/(1-p) 以维持期望值不变。

    推理（Inference）时：直接使用所有激活值，不做修改。训练时的 1/(1-p) 缩放
    （"反向 dropout"）意味着测试时无需额外校正。

    数学表达：h_drop[i] = h[i] * mask[i] / (1 - p)，其中 mask[i] ~ Bernoulli(1 - p)

    直觉：dropout 强制冗余。如果任何神经元都可能缺席，网络就不能依赖单个
    神经元来编码某个模式。信息被分散到许多神经元上——一种学习到的集成。
    Srivastava et al. 证明这近似等价于对 2^n 个子网络取平均（n 为隐藏单元数），
    相当于以零额外推理成本实现了大规模隐式集成。

    路标：生产级 Transformer 通常使用 dropout=0.1。这里使用更高的比率（0.3）
    是因为我们的模型较小，过拟合非常严重。更大的模型由于参数量本身就有
    更好的隐式正则化效果。
    """
    if not training or drop_prob == 0.0:
        return activations

    scale = 1.0 / (1.0 - drop_prob)
    result: list[Value] = []
    for act in activations:
        if random.random() < drop_prob:
            # 将该激活值置零——在本训练步中它被"丢弃"了。
            # 我们创建一个与计算图断开的新 Value(0)，因此没有梯度
            # 会回流经过该神经元。这是关键机制：被丢弃时该神经元不会
            # 收到梯度更新，从而防止了共适应。
            result.append(Value(0.0))
        else:
            # 缩放存活的激活值以补偿缺失的神经元。
            # 若不缩放，激活值之和的期望会缩小 (1-p) 倍，
            # 导致训练/测试的不匹配。
            result.append(act * scale)
    return result


class EarlyStopper:
    """监控验证损失（Loss）并发出何时停止训练的信号。

    跟踪迄今为止看到的最佳验证损失。如果验证损失连续 `patience` 次检查
    未能改善，则发出应停止训练的信号。

    这防止了模型在已经学会可泛化模式后继续记忆训练数据。验证损失曲线
    通常呈 U 形：模型学习真实模式时下降，到达最低点后，随着模型开始
    记忆噪声而上升。早停在最低点附近停止训练。

    路标：生产系统通常在最佳验证损失时保存模型检查点，并在停止后恢复
    该检查点。这里我们跳过检查点保存——目的是演示效果，而非构建
    生产级训练循环。
    """

    def __init__(self, patience: int):
        self.patience = patience
        self.best_loss = float('inf')
        self.counter = 0

    def check(self, val_loss: float) -> bool:
        """如果应停止训练则返回 True。"""
        if val_loss < self.best_loss:
            self.best_loss = val_loss
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


# === 前向传播与损失 ===

def forward(
    context: list[int],
    params: dict[str, list[list[Value]]],
    training: bool = True,
    use_dropout: bool = False,
    drop_prob: float = 0.0,
) -> list[Value]:
    """字符级 MLP 的前向传播。

    1. 查找每个上下文字符的嵌入向量
    2. 拼接成单个输入向量
    3. 隐藏层：线性变换 -> tanh 激活 -> 可选 dropout
    4. 输出层：线性变换 -> logits

    该架构足够简单，使每种正则化技术的效果在训练/验证损失差距中清晰可见。
    """
    # 第1步：嵌入查找与拼接
    # 每个上下文字符变为 N_EMBD 维向量；我们将它们拼接成
    # 单个 (CONTEXT_SIZE * N_EMBD) 维的输入。
    emb_concat: list[Value] = []
    for idx in context:
        emb_concat.extend(params['emb'][idx])

    # 第2步：隐藏层 — h = tanh(W1 @ x + b1)
    hidden: list[Value] = []
    w1 = params['w1']
    b1 = params['b1'][0]
    for i in range(N_HIDDEN):
        act = b1[i]
        for j in range(len(emb_concat)):
            act = act + w1[i][j] * emb_concat[j]
        hidden.append(act.tanh())

    # 第3步：对隐藏激活值应用 dropout（仅在训练时且启用的情况下）
    if use_dropout:
        hidden = apply_dropout(hidden, drop_prob, training)

    # 第4步：输出层 — logits = W2 @ h + b2
    w2 = params['w2']
    b2 = params['b2'][0]
    logits: list[Value] = []
    for i in range(len(w2)):
        act = b2[i]
        for j in range(N_HIDDEN):
            act = act + w2[i][j] * hidden[j]
        logits.append(act)

    return logits


def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax：在 exp 之前减去最大值以防止溢出。"""
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def eval_loss(
    xs: list[list[int]],
    ys: list[int],
    params: dict[str, list[list[Value]]],
) -> float:
    """在所有样本上计算无 dropout 的损失（推理模式）。

    不应用 dropout——推理时所有神经元都处于激活状态。
    对于200个名字（总共约1500个样本），计算全集是可行的，
    且能给出没有采样噪声的准确损失估计。
    """
    total = 0.0
    for i in range(len(xs)):
        logits = forward(xs[i], params, training=False, use_dropout=False)
        # 在原始浮点数上计算 softmax（评估不需要自动微分）
        max_val = max(v.data for v in logits)
        exp_vals = [math.exp(v.data - max_val) for v in logits]
        exp_sum = sum(exp_vals)
        prob_target = max(exp_vals[ys[i]] / exp_sum, 1e-10)
        total += -math.log(prob_target)

    return total / len(xs)


# === 训练循环 ===

def train_model(
    train_xs: list[list[int]],
    train_ys: list[int],
    val_xs: list[list[int]],
    val_ys: list[int],
    vocab_size: int,
    config_name: str,
    use_dropout: bool = False,
    drop_prob: float = 0.0,
    use_weight_decay: bool = False,
    weight_decay_lam: float = 0.0,
    use_early_stopping: bool = False,
) -> tuple[float, float, int]:
    """训练一种模型配置并返回 (train_loss, val_loss, steps_run)。

    每种配置从全新的随机初始化开始（重置随机种子以公平比较），
    最多训练 NUM_STEPS 步。不同运行之间唯一的区别是所应用的正则化策略。
    """
    # 重置随机种子以公平比较：每种配置从相同的随机状态开始。
    # 否则不同的权重初始化会混淆比较结果。
    random.seed(42)

    params = init_model(vocab_size)
    param_list = get_all_params(params)

    # SGD 使正则化效果最纯净——没有优化器级别的隐式正则化
    #（Adam 的自适应学习率本身就是一种隐式正则化）。
    stopper = EarlyStopper(EARLY_STOP_PATIENCE) if use_early_stopping else None
    steps_run = 0

    print(f"\n--- {config_name} ---")

    for step in range(NUM_STEPS):
        # 单样本 SGD（最纯粹意义上的随机梯度下降）。
        # 标量自动微分使批处理代价高昂——每个样本都要构建完整的
        # 计算图。单样本更新虽有噪声但速度快。
        idx = random.randint(0, len(train_xs) - 1)

        # 前向传播
        logits = forward(train_xs[idx], params, training=True,
                         use_dropout=use_dropout, drop_prob=drop_prob)
        probs = softmax(logits)
        loss = -safe_log(probs[train_ys[idx]])

        # 反向传播（Backpropagation）
        loss.backward()

        # 带线性学习率（Learning Rate）衰减的 SGD 更新
        lr_t = LEARNING_RATE * (1.0 - step / NUM_STEPS)
        for p in param_list:
            # 权重衰减（L2 正则化）：将 lambda * theta 加到梯度上。
            # 数学：L_total = L_data + (lambda/2) * sum(theta^2)
            # 梯度：dL/d(theta) = dL_data/d(theta) + lambda * theta
            # 因此更新变为：theta -= lr * (grad + lambda * theta)
            #
            # 直觉：大权重意味着模型对微小输入变化非常敏感——它记住了
            # 特定的训练样本。权重衰减每步将权重向零收缩，推动模型
            # 趋向更简单的解和更平滑的决策边界。
            #
            # 我们直接在更新中应用权重衰减，而非通过自动微分计算图，
            # 因为在标量自动微分中每步对数千个 Value 节点构建平方和
            # 的开销过大。
            if use_weight_decay:
                p.data -= lr_t * (p.grad + weight_decay_lam * p.data)
            else:
                p.data -= lr_t * p.grad
            p.grad = 0.0

        steps_run = step + 1

        # 定期评估
        if (step + 1) % EVAL_INTERVAL == 0:
            t_loss = eval_loss(train_xs, train_ys, params)
            v_loss = eval_loss(val_xs, val_ys, params)
            print(f"  步骤 {step + 1:>4}/{NUM_STEPS} | 训练: {t_loss:.4f} | 验证: {v_loss:.4f}")

            # 早停检查
            if stopper is not None and stopper.check(v_loss):
                print(f"  ** 在步骤 {step + 1} 触发早停（patience={EARLY_STOP_PATIENCE}）")
                break

    # 最终评估
    final_train = eval_loss(train_xs, train_ys, params)
    final_val = eval_loss(val_xs, val_ys, params)
    print(f"  最终     | 训练: {final_train:.4f} | 验证: {final_val:.4f}")

    return final_train, final_val, steps_run


# === 比较与结果 ===

if __name__ == "__main__":
    # -- 加载并准备数据 --
    print("正在加载数据...")
    names = load_data(DATA_URL, DATA_FILE)

    # 构建词汇表：26个小写字母 + '.' 边界 Token（词元）
    chars = sorted(set(''.join(names)))
    chars = ['.'] + chars  # '.' 在索引0处作为边界/填充 Token
    stoi = {ch: i for i, ch in enumerate(chars)}
    vocab_size = len(chars)

    # 使用名字的子集，使标量自动微分下的训练可行。
    # 更小的训练集使过拟合更加明显，这正是我们所需要的
    # ——它放大了正则化信号。
    random.shuffle(names)
    names = names[:MAX_NAMES]

    print(f"使用 {len(names)} 个名字（子集），词汇表大小：{vocab_size}")

    # 在构建样本之前按 80/20 划分数据。
    # 按名字（而非样本）划分可防止数据泄漏：没有名字同时出现在
    # 训练集和验证集中，因此模型无法在训练时记住特定名字
    # 然后在验证时获得分数。
    split_idx = int(0.8 * len(names))
    train_names = names[:split_idx]
    val_names = names[split_idx:]

    train_xs, train_ys = build_dataset(train_names, stoi, CONTEXT_SIZE)
    val_xs, val_ys = build_dataset(val_names, stoi, CONTEXT_SIZE)

    print(f"训练样本数：{len(train_xs)}，验证样本数：{len(val_xs)}")
    print(f"每个模型的参数量：{vocab_size * N_EMBD + N_HIDDEN * CONTEXT_SIZE * N_EMBD + N_HIDDEN + vocab_size * N_HIDDEN + vocab_size}")

    # -- 运行五种训练配置 --
    # 每种配置使用相同的架构和初始化（通过重置随机种子）。
    # 唯一的变量是正则化策略。这种控制实验隔离了每种技术的效果。

    results: list[tuple[str, float, float, int]] = []

    # 配置1：无正则化（基线——预期会过拟合）
    t, v, s = train_model(
        train_xs, train_ys, val_xs, val_ys, vocab_size,
        config_name="无正则化（基线）",
    )
    results.append(("无正则化", t, v, s))

    # 配置2：仅 Dropout
    t, v, s = train_model(
        train_xs, train_ys, val_xs, val_ys, vocab_size,
        config_name=f"仅 Dropout（p={DROPOUT_P}）",
        use_dropout=True, drop_prob=DROPOUT_P,
    )
    results.append((f"Dropout（p={DROPOUT_P}）", t, v, s))

    # 配置3：仅权重衰减
    t, v, s = train_model(
        train_xs, train_ys, val_xs, val_ys, vocab_size,
        config_name=f"仅权重衰减（lambda={WEIGHT_DECAY}）",
        use_weight_decay=True, weight_decay_lam=WEIGHT_DECAY,
    )
    results.append((f"权重衰减（l={WEIGHT_DECAY}）", t, v, s))

    # 配置4：Dropout + 权重衰减（组合）
    t, v, s = train_model(
        train_xs, train_ys, val_xs, val_ys, vocab_size,
        config_name=f"Dropout + 权重衰减（p={DROPOUT_P}, lambda={WEIGHT_DECAY}）",
        use_dropout=True, drop_prob=DROPOUT_P,
        use_weight_decay=True, weight_decay_lam=WEIGHT_DECAY,
    )
    results.append(("Dropout + 权重衰减", t, v, s))

    # 配置5：早停（监控验证损失，上升时停止）
    t, v, s = train_model(
        train_xs, train_ys, val_xs, val_ys, vocab_size,
        config_name=f"早停（patience={EARLY_STOP_PATIENCE}）",
        use_early_stopping=True,
    )
    results.append(("早停", t, v, s))

    # -- 打印比较表 --
    # "差距"列是关键指标：它度量模型在未见数据上的表现比训练数据差多少。
    # 差距大 = 过拟合。有效的正则化在保持低验证损失的同时缩小该差距。
    print("\n\n" + "=" * 78)
    print("正则化方法比较")
    print("=" * 78)
    print(f"{'策略':<28} {'训练':>8} {'验证':>8} {'差距':>8} {'步数':>7}")
    print("-" * 78)
    for name, train_loss, val_loss, steps in results:
        gap = val_loss - train_loss
        print(f"{name:<28} {train_loss:>8.4f} {val_loss:>8.4f} {gap:>+8.4f} {steps:>7}")
    print("-" * 78)

    # 根据验证损失找出最佳配置
    best = min(results, key=lambda r: r[2])
    print(f"\n最佳泛化：{best[0]}（验证损失：{best[2]:.4f}）")

    # -- 解读指南 --
    print("\n结果解读：")
    print("  - 差距 = 验证损失 - 训练损失。正差距 = 过拟合。")
    print("  - 基线（无正则化）应显示最大差距。")
    print("  - Dropout 强制冗余：没有单个神经元能独自记忆某个模式。")
    print("  - 权重衰减将权重向零收缩，倾向于更简单的模型。")
    print("  - 早停在模型记忆训练噪声之前停止训练。")
    print("  - 组合策略通常能实现最佳泛化效果。")
