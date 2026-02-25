"""
注意力机制（Attention）的替代方案——状态空间模型（State Space Model）如何通过选择性状态转换
在线性时间内处理序列。
"""
# 参考文献：Gu & Dao, "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"
# (2023)。本实现从零构建一个简化版的 Mamba 风格 SSM（状态空间模型）：连续时间状态空间
# 公式、欧拉离散化，以及使 SSM 具有内容感知能力的选择性机制。使用字符级名称生成任务
# 进行训练（Training），以便与 microgpt.py（基于注意力机制）和 micrornn.py（基于循环）
# 进行直接比较。

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构——维度选择与 microgpt 一致，以便直接比较
N_EMBD = 16          # 嵌入（Embedding）/模型维度（Mamba 论文中的 D）
N_STATE = 8          # 每个通道的 SSM 隐藏状态维度（论文中的 N）
BLOCK_SIZE = 16      # 最大序列长度（上下文窗口）
N_LAYER = 1          # 堆叠的 SSM 层数

# 训练参数
LEARNING_RATE = 0.01  # Adam 基础学习率（Learning Rate）
BETA1 = 0.85          # Adam 一阶矩衰减
BETA2 = 0.99          # Adam 二阶矩衰减
EPS_ADAM = 1e-8       # Adam epsilon
NUM_STEPS = 800       # 总训练步数
TRAIN_SIZE = 250      # 小训练子集，以适应标量自动微分的计算量

DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 路标：总共约 2,800 个参数（Parameter）。真实的 Mamba 模型有数亿个。
# 架构实现了相同的选择性扫描机制；这个玩具规模的模型可以在 CPU 上
# 几分钟内完成训练。N_STATE=8 非常小——生产级 SSM 使用
# N=16 配合 D_MODEL=768+，每层具有更大的容量。


# === 数据加载 ===

def load_data(url: str, filename: str) -> list[str]:
    """下载并解析训练语料库。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)

    with open(filename, "r") as f:
        docs = [line.strip() for line in f if line.strip()]

    return docs


# === 标量自动微分引擎 ===

class Value:
    """带有反向模式自动微分的标量值。

    通过 ._children 和 ._local_grads 追踪计算历史，利用链式法则实现
    梯度（Gradient）计算。每个前向操作将其局部导数（dout/dinput）存储
    为闭包，然后 backward() 以逆拓扑序回放计算图，累积梯度。
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data          # 标量浮点值
        self.grad = 0.0           # 累积梯度（dLoss/dself）
        self._children = children # 计算图中的父节点 Value
        self._local_grads = local_grads  # 每个子节点的 dself/dchild

    # 算术运算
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

    # 激活函数
    def tanh(self):
        # d(tanh(x))/dx = 1 - tanh(x)^2
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t ** 2,))

    def exp(self):
        # d(e^x)/dx = e^x
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self):
        # d(log(x))/dx = 1/x
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def relu(self):
        # d(relu(x))/dx = 1 if x > 0 else 0
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def backward(self):
        """通过反向模式自动微分计算梯度。

        构建计算图的拓扑排序，然后利用链式法则反向传播梯度。
        """
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)

        # 种子：损失对自身的梯度为 1
        self.grad = 1.0

        # 逆拓扑序：梯度从输出反向流向输入
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                # 链式法则：dLoss/dchild += dLoss/dv * dv/dchild
                child.grad += local_grad * v.grad


# --- 本脚本中的自动微分 ---
# 此 Value 类完全遵循标准接口。
# 完整规范请参见 docs/autograd-interface.md。


# === 参数初始化 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """使用高斯噪声初始化权重（Weight）矩阵。

    标准差 0.08 是根据经验为这个小模型选择的。
    较大的模型通常使用 std = 1/sqrt(d_in)（Xavier/Glorot 初始化）。
    """
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def make_vector(size: int, val: float = 0.0) -> list[Value]:
    """将偏置向量初始化为常数值。"""
    return [Value(val) for _ in range(size)]


# === 核心运算 ===

def linear(x: list[Value], w: list[list[Value]], b: list[Value] | None = None) -> list[Value]:
    """矩阵-向量乘法：y = W @ x + b（偏置可选）。

    对于形状为 [n_out, n_in] 的权重矩阵 W 和形状为 [n_in] 的输入向量 x，
    计算形状为 [n_out] 的输出 y。
    """
    y = [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]
    if b is not None:
        y = [y_i + b_i for y_i, b_i in zip(y, b)]
    return y


def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax：将 logits 转换为概率。

    在 exp() 之前减去最大值以防止溢出。Softmax 具有平移不变性，
    因此不会改变结果。
    数学公式：softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
    """
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def safe_log(prob: Value) -> Value:
    """裁剪对数，用于损失（Loss）计算中的数值稳定性。

    防止 log(0) 返回 -inf 并破坏梯度反向传播（Backpropagation）。
    关键：保留 `prob` 作为子节点，以确保梯度在计算图中正常流动。
    """
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


def rmsnorm(x: list[Value]) -> list[Value]:
    """均方根归一化：将向量缩放到单位 RMS 幅度。

    RMSNorm 是不包含均值中心化的层归一化（Layer Normalization）。
    运算更少，经验上效果同样好（用于 LLaMA、Gemma、Mamba-2）。
    数学公式：RMSNorm(x) = x / sqrt(mean(x^2) + eps)
    """
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


# === SSM 层（离散化状态空间模型） ===

# 连续时间状态空间模型定义如下：
#   dx/dt = A*x + B*u        （状态方程）
#   y     = C*x              （输出方程）
#
# 其中：
#   x(t) 是隐藏状态向量（维度 N = N_STATE）
#   u(t) 是标量输入信号
#   y(t) 是标量输出
#   A 是状态转移矩阵（N x N，但为了效率我们使用对角矩阵）
#   B 是输入投影向量（N x 1）
#   C 是输出投影向量（1 x N）
#
# 为了处理离散序列（Token），我们使用欧拉方法进行离散化：
#   A_bar = I + delta * A    （矩阵指数 exp(delta*A) 的欧拉近似）
#   B_bar = delta * B
#   x_k   = A_bar * x_{k-1} + B_bar * u_k
#   y_k   = C * x_k
#
# 路标：精确离散化使用矩阵指数 A_bar = exp(delta*A)
# 和 B_bar = A^{-1}(exp(delta*A) - I)*B。欧拉法是一阶近似，
# 对于较小的 delta 效果良好。S4 使用双线性（Tustin）方法。
# 我们使用欧拉法是因为它最简单，而且这是一个教学性实现。

def init_ssm_params() -> dict:
    """初始化选择性 SSM 模型的参数。

    每个 SSM 层的架构：
    - 输入投影：映射 N_EMBD -> N_EMBD（预处理）
    - A 对角线：N_STATE 个值（对数参数化以保持稳定性）
    - delta 投影：N_EMBD -> N_EMBD（依赖输入的步长）
    - B 投影：N_EMBD -> N_STATE（依赖输入，即"选择性"部分）
    - C 投影：N_EMBD -> N_STATE（依赖输入）
    - 输出投影：N_EMBD -> N_EMBD

    选择性机制：在经典 SSM（S4、LSSL）中，B 和 C 是固定的学习参数。
    Mamba 的关键创新是让 B 和 C 成为输入 u_k 的函数。
    这意味着状态转移在每个时间步根据模型正在读取的内容而变化，
    赋予它内容感知过滤能力——根据输入选择性地记住或遗忘信息。
    """
    params = {}

    # Token（词元）和位置嵌入（Embedding）（与 microgpt 相同的模式）
    params['wte'] = make_matrix(VOCAB_SIZE, N_EMBD)
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)

    for layer_idx in range(N_LAYER):
        prefix = f'layer{layer_idx}'

        # 输入投影：在 SSM 扫描之前处理嵌入
        params[f'{prefix}.in_proj'] = make_matrix(N_EMBD, N_EMBD)

        # A 对角线：初始化为负值（对数空间），使 exp(A) < 1，
        # 确保状态衰减而非爆炸。这是 S4 中 HiPPO 初始化的关键洞察：
        # 状态矩阵应该是稳定的。
        # 我们使用 A_i = -exp(log_A_i) 来保证 A < 0。
        #
        # 路标：真实的 SSM 使用 HiPPO 初始化 A 矩阵——结构化矩阵
        # 使状态能近似输入历史的多项式基，从而实现长程记忆。
        # 我们使用简化的随机初始化。
        params[f'{prefix}.log_A'] = [Value(random.gauss(-1.0, 0.3))
                                     for _ in range(N_STATE)]

        # Delta 投影：从输入计算离散化步长。
        # delta 控制每个时间步吸收多少新信息。
        # delta 大 = 吸收更多输入，delta 小 = 保留更多状态。
        # 参数化为 softplus(linear(x)) 以确保 delta > 0。
        params[f'{prefix}.delta_proj'] = make_matrix(N_EMBD, N_EMBD)
        params[f'{prefix}.delta_bias'] = make_vector(N_EMBD, -2.0)
        # 偏置初始化为 -2.0，使 softplus(-2) ≈ 0.13，给出适中的步长

        # 选择性 B 和 C 投影：这些是 Mamba 的关键创新。
        # 不再使用固定的 B 和 C 矩阵，而是从输入计算它们：
        #   B_k = W_B @ u_k    （依赖输入的输入投影）
        #   C_k = W_C @ u_k    （依赖输入的输出投影）
        # 这使 SSM 具有内容感知能力：它可以根据当前读取的内容
        # 选择在状态中存储什么。
        params[f'{prefix}.W_B'] = make_matrix(N_STATE, N_EMBD)
        params[f'{prefix}.W_C'] = make_matrix(N_STATE, N_EMBD)

        # 输出投影：将 SSM 输出映射回模型维度
        params[f'{prefix}.out_proj'] = make_matrix(N_EMBD, N_EMBD)

    # 语言模型头：将最终隐藏状态投影为词汇表 logits
    params['lm_head'] = make_matrix(VOCAB_SIZE, N_EMBD)

    return params


# === 选择性扫描（MAMBA 的核心操作） ===

def selective_scan(
    u: list[Value],
    ssm_state: list[Value],
    params: dict,
    prefix: str,
) -> tuple[list[Value], list[Value]]:
    """处理一个时间步的选择性 SSM。

    这是 Mamba 架构的核心。与注意力机制（Attention）（将当前 Token 与所有先前
    Token 进行 O(n^2) 比较）不同，SSM 维护一个固定大小的状态向量，
    在每一步以 O(1) 的复杂度演化。操作序列：

    1. 计算依赖输入的 B_k 和 C_k（选择性机制）
    2. 计算依赖输入的 delta_k（离散化步长）
    3. 离散化：A_bar = 1 + delta*A, B_bar = delta*B（欧拉方法）
    4. 更新状态：x_k = A_bar * x_{k-1} + B_bar * u_k
    5. 计算输出：y_k = C_k . x_k

    状态 x 携带整个历史的压缩摘要，在每一步更新。这与注意力机制有本质区别，
    注意力机制的"记忆"是所有过去 Token 的完整 KV 缓存（KV-Cache）。

    数学到代码的映射：
        u_k           -> u（输入向量，形状 [N_EMBD]）
        x_{k-1}       -> ssm_state（先前隐藏状态，[N_STATE * N_EMBD]）
        B_k = W_B@u_k -> B_k（依赖输入，[N_STATE]）
        C_k = W_C@u_k -> C_k（依赖输入，[N_STATE]）
        delta_k       -> delta（投影输入的 softplus，[N_EMBD]）
        A_bar = 1+d*A -> a_bar（对角 A 的欧拉离散化）
        B_bar = d*B   -> b_bar（欧拉离散化）
        x_k = A_bar*x_{k-1} + B_bar*u_k -> 每个通道的新状态
        y_k = C_k . x_k -> 每个通道的输出

    路标：生产级 Mamba 使用并行扫描实现 O(n) 的并行训练；
    我们的标量循环每次处理一个时间步（顺序执行）。
    """
    # 第1步：计算依赖输入的 B 和 C（选择性机制）
    # 在经典 SSM 中，B 和 C 是训练期间学习的固定参数。
    # Mamba 将它们变为当前输入的函数，使模型可以根据内容
    # 决定存储什么信息（B）以及检索什么信息（C）。
    B_k = linear(u, params[f'{prefix}.W_B'])  # [N_STATE]
    C_k = linear(u, params[f'{prefix}.W_C'])  # [N_STATE]

    # 第2步：从输入计算 delta（离散化步长）。
    # delta 控制此时间步连续动力学的"速度"：
    # delta 大会吸收更多输入并衰减更多状态；delta 小会保留
    # 现有状态并忽略输入。这是另一种形式的选择性——
    # 模型根据内容控制自身的时间分辨率。
    delta_pre = linear(u, params[f'{prefix}.delta_proj'], params[f'{prefix}.delta_bias'])

    # Softplus 确保 delta > 0：softplus(x) = log(1 + exp(x))
    # 梯度：d(softplus)/dx = sigmoid(x) = exp(x) / (1 + exp(x))
    delta = []
    for d in delta_pre:
        d_clamped = min(d.data, 20.0)  # 裁剪以防止 exp() 溢出
        sp_val = math.log(1.0 + math.exp(d_clamped))
        sp_grad = math.exp(d_clamped) / (1.0 + math.exp(d_clamped))
        delta.append(Value(sp_val, (d,), (sp_grad,)))

    # 第3步：获取 A 对角线。A = -exp(log_A) 保证 A < 0，
    # 使状态自然衰减。否则状态会指数增长。
    log_A = params[f'{prefix}.log_A']
    A_diag = []
    for la in log_A:
        neg_exp = -math.exp(la.data)
        # d(-exp(log_A))/d(log_A) = -exp(log_A)
        A_diag.append(Value(neg_exp, (la,), (neg_exp,)))

    # 第4步：离散化并扫描——独立处理每个 N_EMBD 通道
    # 每个通道 d 有自己的 N_STATE 维状态向量。
    # 这是关键的效率洞察：N_EMBD 个独立的标量 SSM 并行运行，
    # 每个有自己的 delta，但共享 B 和 C。
    new_state = []
    y_channels = []

    for d in range(N_EMBD):
        delta_d = delta[d]  # 每通道离散化步长
        y_d = Value(0.0)    # 每通道输出累加器

        for n in range(N_STATE):
            state_idx = d * N_STATE + n

            # 此 (d, n) 元素的欧拉离散化：
            # a_bar = 1 + delta_d * A_n（exp(delta*A) 的标量近似）
            a_bar = Value(1.0) + delta_d * A_diag[n]

            # b_bar = delta_d * B_k[n]
            b_bar = delta_d * B_k[n]

            # 状态更新：x_k[d,n] = a_bar * x_{k-1}[d,n] + b_bar * u[d]
            # 这是离散递推。a_bar 控制保留多少旧状态（衰减），
            # b_bar 控制吸收多少新输入。
            x_new = a_bar * ssm_state[state_idx] + b_bar * u[d]

            new_state.append(x_new)

            # 输出累加：y_d += C_k[n] * x_new
            y_d = y_d + C_k[n] * x_new

        y_channels.append(y_d)

    return y_channels, new_state


# === 模型前向传播 ===

def ssm_forward(
    token_id: int,
    pos_id: int,
    ssm_states: list[list[Value]],
    params: dict,
) -> list[Value]:
    """SSM 模型的单 Token 前向传播。

    ssm_states 列表维护每层的运行隐藏状态——
    类似于 Transformer 中的 KV 缓存（KV-Cache），但大小固定：KV 缓存
    随序列长度 O(n) 增长，而 SSM 状态无论处理多少 Token 都保持不变。

    架构：input -> rmsnorm -> in_proj -> selective_scan -> out_proj -> residual
    """
    # 嵌入：Token + 位置（与 microgpt 相同的模式）
    tok_emb = params['wte'][token_id]
    pos_emb = params['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]

    for layer_idx in range(N_LAYER):
        prefix = f'layer{layer_idx}'
        x_residual = x

        # SSM 层前的预归一化（与 Transformer 预归一化惯例一致）
        x = rmsnorm(x)

        # 输入投影
        u = linear(x, params[f'{prefix}.in_proj'])

        # 选择性扫描：SSM 的核心操作——每个 Token O(1)，而非 O(n)
        y, new_state = selective_scan(u, ssm_states[layer_idx], params, prefix)
        ssm_states[layer_idx] = new_state

        # 输出投影
        x = linear(y, params[f'{prefix}.out_proj'])

        # 残差连接（Residual Connection）：梯度高速通道，与 Transformer 中作用相同
        x = [a + b for a, b in zip(x, x_residual)]

    # 投影到词汇表 logits
    logits = linear(x, params['lm_head'])
    return logits


# === 训练循环 ===

if __name__ == "__main__":
    start_time = time.time()

    # -- 准备词汇表和数据 --
    print("正在加载数据...")
    all_docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(all_docs)

    # 小子集：每一步通过 SSM 递推构建完整的自动微分图
    docs = all_docs[:TRAIN_SIZE]

    # 从所有名称构建词汇表（与 microgpt 相同的字符集）
    unique_chars = sorted(set(''.join(all_docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1

    print(f"已加载 {len(all_docs)} 个文档，使用 {len(docs)} 个进行训练")
    print(f"词汇表大小：{VOCAB_SIZE}（字符 + BOS Token）")

    # 初始化参数
    params = init_ssm_params()

    # 将所有参数展平为单一列表以便优化器管理。
    # params 字典包含 list[Value]（偏置向量、log_A）和
    # list[list[Value]]（权重矩阵）两种类型，因此需要分别处理。
    param_list = []
    for key, val in params.items():
        if isinstance(val, list) and len(val) > 0:
            if isinstance(val[0], Value):
                param_list.extend(val)
            elif isinstance(val[0], list):
                for row in val:
                    param_list.extend(row)

    print(f"参数数量：{len(param_list):,}")
    print(f"每层 SSM 状态大小：{N_STATE * N_EMBD} "
          f"（{N_STATE} 个状态维度 x {N_EMBD} 个通道）\n")

    # 初始化 Adam 优化器状态
    # m：一阶矩（动量），v：二阶矩（方差）
    m = [0.0] * len(param_list)
    v = [0.0] * len(param_list)

    # -- 训练 --
    print("正在训练 SSM...")
    for step in range(NUM_STEPS):
        doc = docs[step % len(docs)]

        # 分词：[BOS, char_0, char_1, ..., char_n, BOS]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        # 为每个新序列将 SSM 状态初始化为零。
        # 每层的形状：[N_EMBD * N_STATE]（N_EMBD 个通道，每个宽度为 N_STATE）。
        # 这是模型的全部"记忆"——与 Transformer 形成对比，
        # 后者的 KV 缓存随序列长度线性增长。
        ssm_states = [[Value(0.0) for _ in range(N_STATE * N_EMBD)]
                       for _ in range(N_LAYER)]

        # 前向传播：依次通过 SSM 处理每个 Token。
        # 总复杂度为 O(n * d * N)——关于序列长度是线性的。
        losses = []
        for pos in range(seq_len):
            input_token = tokens[pos]
            target_token = tokens[pos + 1]

            logits = ssm_forward(input_token, pos, ssm_states, params)
            probs = softmax(logits)

            # 交叉熵损失：-log(p(target))
            loss_t = -safe_log(probs[target_token])
            losses.append(loss_t)

        # 对序列取平均损失（使损失与文档长度无关）
        loss = (1.0 / seq_len) * sum(losses)

        # 反向传播
        loss.backward()

        # Adam 优化器步骤，线性学习率衰减
        lr_t = LEARNING_RATE * (1 - step / NUM_STEPS)

        for i, param in enumerate(param_list):
            m[i] = BETA1 * m[i] + (1 - BETA1) * param.grad
            v[i] = BETA2 * v[i] + (1 - BETA2) * param.grad ** 2

            # 偏差校正：补偿 m 和 v 的零初始化
            m_hat = m[i] / (1 - BETA1 ** (step + 1))
            v_hat = v[i] / (1 - BETA2 ** (step + 1))

            param.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            param.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            elapsed = time.time() - start_time
            print(f"  step {step + 1:>4}/{NUM_STEPS:>4} | loss: {loss.data:.4f} | "
                  f"time: {elapsed:.1f}s")

    training_time = time.time() - start_time
    print(f"\n训练完成。最终损失：{loss.data:.4f}")
    print(f"训练时间：{training_time:.1f}s\n")


    # === 推理（Inference） ===

    TEMPERATURE = 0.5
    NUM_SAMPLES = 20

    print(f"生成 {NUM_SAMPLES} 个样本（temperature={TEMPERATURE}）：\n")

    for sample_idx in range(NUM_SAMPLES):
        # 为每个样本初始化新的 SSM 状态——不同于 Transformer 中
        # 随序列长度线性增长的 KV 缓存，此状态始终是
        # N_STATE * N_EMBD 个标量，与序列长度无关。
        ssm_states = [[Value(0.0) for _ in range(N_STATE * N_EMBD)]
                       for _ in range(N_LAYER)]

        token_id = BOS
        generated = []

        for pos in range(BLOCK_SIZE):
            logits = ssm_forward(token_id, pos, ssm_states, params)

            # 温度缩放：越低越确定性，越高越随机
            scaled_logits = [logit / TEMPERATURE for logit in logits]
            probs = softmax(scaled_logits)

            token_id = random.choices(
                range(VOCAB_SIZE),
                weights=[p.data for p in probs]
            )[0]

            if token_id == BOS:
                break

            generated.append(unique_chars[token_id])

        print(f"  {sample_idx + 1:>2}. {''.join(generated)}")

    # === 架构比较：RNN vs TRANSFORMER vs SSM ===
    #
    # 此比较是概念性的（无运行时基准测试）。三种主要序列建模
    # 范式之间的关键权衡：

    print("\n" + "=" * 70)
    print("RNN vs TRANSFORMER vs SSM：架构比较")
    print("=" * 70)
    print(f"\n{'属性':<25} | {'RNN/GRU':<18} | {'Transformer':<18} | {'SSM (Mamba)':<18}")
    print("-" * 85)
    print(f"{'每步计算量':<25} | {'O(1)':<18} | {'O(n)':<18} | {'O(1)':<18}")
    print(f"{'完整序列':<25} | {'O(n * d^2)':<18} | {'O(n^2 * d)':<18} | {'O(n * d * N)':<18}")
    print(f"{'内存（推理）':<25} | {'O(d)':<18} | {'O(n * d)':<18} | {'O(d * N)':<18}")
    print(f"{'训练可并行':<25} | {'否':<18} | {'是':<18} | {'是（scan）':<18}")
    print(f"{'内容感知':<25} | {'是（门控）':<18} | {'是（QKV）':<18} | {'是（选择性）':<18}")
    print(f"{'长程记忆':<25} | {'弱':<18} | {'精确':<18} | {'压缩':<18}")

    print(f"\n其中 n=序列长度, d=模型维度, N=状态维度")

    # 为什么 SSM 重要：它们结合了两种前代架构的最佳特性
    print("\n核心洞察：SSM 实现了两全其美。")
    print("  - 像 RNN：O(1) 每步计算量和固定大小的状态（无 KV 缓存）")
    print("  - 像 Transformer：可并行化训练（通过卷积/扫描视角）")
    print("  - Mamba 的补充：内容感知的状态转移（选择性机制）")
    print("    使 B、C 依赖输入，让模型选择记住什么")

    # 路标：生产级系统有何不同
    print("\n生产级差异：")
    print("  - 并行扫描：递推上的前缀和，GPU 上 O(log n) 并行")
    print("  - 硬件感知扫描：将离散化 + 扫描融合到一个 CUDA 核函数中")
    print("  - HiPPO 初始化：结构化 A 矩阵用于长程记忆")
    print("  - Mamba-2：SSD（结构化状态空间对偶）通过共享的")
    print("    矩阵乘法框架连接 SSM 和注意力机制")

    print(f"\n总运行时间：{time.time() - start_time:.1f}s")
