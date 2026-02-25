"""
在注意力机制征服一切之前 —— 如何用循环（Recurrent）结构建模序列，
以及为什么门控机制是让 RNN（循环神经网络）真正有效的突破。
"""
# 参考文献：基础 RNN 可追溯到 1980 年代 (Rumelhart et al.)。
# GRU（门控循环单元）由 Cho et al. 提出，"Learning Phrase Representations
# using RNN Encoder-Decoder for Statistical Machine Translation" (2014)。
# 本实现在相同的字符级语言建模任务上并排展示两者，
# 以说明门控机制为何重要。

from __future__ import annotations

import math
import os
import random
import urllib.request

random.seed(42)


# === 常量与超参数 ===

N_HIDDEN = 32       # 隐藏状态维度（为 7 分钟运行时间而设的紧凑尺寸）
SEQ_LEN = 16        # 最大序列长度
LEARNING_RATE = 0.1   # SGD 学习率 —— 比 microgpt 的 Adam 高 10 倍，
                      # 因为普通 SGD 需要更大的步长来补偿缺少自适应学习率
NUM_STEPS = 3000    # 每个模型的训练步数（3000 基础 RNN + 3000 GRU）
TRAIN_SIZE = 200    # 小训练子集，使每个名字在 3000 步中被看到约 15 次

DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 提示：每个模型约 800 个参数（基础 RNN 和 GRU 的大小相近）。
# 生产级 RNN 有数百万参数。架构是正确的；这只是教学用途的玩具规模。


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
    """一个支持反向模式自动微分的标量值。

    通过 ._children 和 ._local_grads 跟踪计算历史，利用链式法则实现
    梯度计算。每个前向操作将其局部导数（∂out/∂input）存储为闭包，
    然后 backward() 按反向拓扑顺序回放计算图，累积梯度。
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data          # 标量浮点值
        self.grad = 0.0           # 累积梯度（∂Loss/∂self）
        self._children = children # 计算图中的父节点 Value
        self._local_grads = local_grads  # 每个子节点的 ∂self/∂child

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

    def sigmoid(self):
        # sigmoid(x) = 1 / (1 + exp(-x))
        # d(sigmoid(x))/dx = sigmoid(x) * (1 - sigmoid(x))
        # 这是 GRU 的门控激活函数：[0,1] 范围内的值充当"遗忘"
        # 和"更新"权重。当 sigmoid(x) ≈ 0 时，门阻断信息；
        # 当 ≈ 1 时，门让信息通过。
        s = 1.0 / (1.0 + math.exp(-self.data))
        return Value(s, (self,), (s * (1 - s),))

    def exp(self):
        # d(e^x)/dx = e^x
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self):
        # d(log(x))/dx = 1/x
        # 假设输入已经被截断（参见下面的 safe_log）
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def relu(self):
        # d(relu(x))/dx = 1 if x > 0 else 0
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def backward(self):
        """通过反向模式自动微分计算梯度。

        构建计算图的拓扑排序，然后使用链式法则反向传播梯度。
        对于复合函数 f(g(h(x)))，链式法则说 df/dx = (df/dg) * (dg/dh) * (dh/dx)。
        拓扑排序确保我们在需要 df/dh 之前先计算 df/dg。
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

        # 反向拓扑顺序：梯度从输出流向输入
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                # 链式法则：∂Loss/∂child += ∂Loss/∂v * ∂v/∂child
                child.grad += local_grad * v.grad


# --- 本脚本中的自动微分差异 ---
# 此 Value 类遵循标准接口（详见 docs/autograd-interface.md），
# 并新增了以下内容：
# - sigmoid()：GRU 门控计算（z_t 和 r_t）所需
# 基础操作（add、mul、tanh、exp、relu、pow、backward）
# 与标准规范完全相同。


# === 参数初始化 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """用高斯噪声初始化权重矩阵。

    标准差 0.08 是为这个微型模型经验选择的。
    较大的模型通常使用 std = 1/sqrt(d_in)（Xavier/Glorot 初始化）。
    """
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def init_vanilla_rnn_params():
    """初始化基础 RNN 的参数。

    基础 RNN 更新规则：
        h_t = tanh(W_xh @ x_t + W_hh @ h_{t-1} + b_h)
        y_t = W_hy @ h_t + b_y

    返回包含权重矩阵的 state_dict。
    """
    params = {}
    params['W_xh'] = make_matrix(N_HIDDEN, VOCAB_SIZE)  # 输入到隐藏
    params['W_hh'] = make_matrix(N_HIDDEN, N_HIDDEN)    # 隐藏到隐藏（循环）
    params['b_h'] = [Value(0.0) for _ in range(N_HIDDEN)]  # 隐藏偏置

    params['W_hy'] = make_matrix(VOCAB_SIZE, N_HIDDEN)  # 隐藏到输出
    params['b_y'] = [Value(0.0) for _ in range(VOCAB_SIZE)]  # 输出偏置

    return params


def init_gru_params():
    """初始化 GRU（门控循环单元）的参数。

    GRU 更新规则：
        z_t = sigmoid(W_xz @ x_t + W_hz @ h_{t-1})           # 更新门
        r_t = sigmoid(W_xr @ x_t + W_hr @ h_{t-1})           # 重置门
        h_candidate = tanh(W_xh @ x_t + W_hh @ (r_t * h_{t-1}))
        h_t = (1 - z_t) * h_{t-1} + z_t * h_candidate       # 插值

    GRU 每种门类型（z、r、h）使用 3 个权重矩阵，参数数量是基础 RNN
    的两倍，但起作用的是门控机制而非参数数量。
    """
    params = {}
    # 更新门
    params['W_xz'] = make_matrix(N_HIDDEN, VOCAB_SIZE)
    params['W_hz'] = make_matrix(N_HIDDEN, N_HIDDEN)

    # 重置门
    params['W_xr'] = make_matrix(N_HIDDEN, VOCAB_SIZE)
    params['W_hr'] = make_matrix(N_HIDDEN, N_HIDDEN)

    # 候选隐藏状态
    params['W_xh'] = make_matrix(N_HIDDEN, VOCAB_SIZE)
    params['W_hh'] = make_matrix(N_HIDDEN, N_HIDDEN)

    # 输出投影（与基础 RNN 结构相同）
    params['W_hy'] = make_matrix(VOCAB_SIZE, N_HIDDEN)
    params['b_y'] = [Value(0.0) for _ in range(VOCAB_SIZE)]

    return params


# === 核心运算 ===

def linear(x: list[Value], w: list[list[Value]], b: list[Value] = None) -> list[Value]:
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

    Softmax 具有平移不变性：softmax(x) = softmax(x - c) 对任意 c 成立。
    我们在 exp() 之前减去 max(x) 以防止溢出。
    """
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def safe_log(prob: Value) -> Value:
    """截断对数，用于损失计算中的数值稳定性。

    防止 log(0) 返回 -inf 破坏梯度反向传播。
    关键：我们必须将 `prob` 保留为子节点，这样梯度才能通过
    计算图流回。
    """
    clamped = max(prob.data, 1e-10)
    # 手动构建 log 节点，将 prob 作为其子节点，保留计算图。
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === 基础 RNN 前向传播 ===

def vanilla_rnn_forward(
    x: list[Value], h_prev: list[Value], params: dict
) -> tuple[list[Value], list[Value]]:
    """基础 RNN 的单步前向传播。

    数学公式：h_t = tanh(W_xh @ x_t + W_hh @ h_{t-1} + b_h)
              y_t = W_hy @ h_t + b_y

    循环连接（W_hh @ h_{t-1}）使其具有"循环"性 ——
    隐藏状态携带了前一时间步的信息。然而，
    通过此循环进行反向传播会导致梯度被 W_hh 反复相乘，
    根据 W_hh 的谱半径导致指数衰减（梯度消失）或爆炸。

    返回：(logits, new_hidden_state)
    """
    # 计算新的隐藏状态
    h_input = linear(x, params['W_xh'])
    h_recurrent = linear(h_prev, params['W_hh'])
    h_combined = [h_i + h_r + params['b_h'][i] for i, (h_i, h_r) in enumerate(zip(h_input, h_recurrent))]
    h = [h_i.tanh() for h_i in h_combined]

    # 计算输出 logits
    logits = linear(h, params['W_hy'], params['b_y'])

    return logits, h


# === GRU 前向传播 ===

def gru_forward(
    x: list[Value], h_prev: list[Value], params: dict
) -> tuple[list[Value], list[Value]]:
    """GRU 的单步前向传播。

    数学公式：
        z_t = sigmoid(W_xz @ x_t + W_hz @ h_{t-1})           # 更新门
        r_t = sigmoid(W_xr @ x_t + W_hr @ h_{t-1})           # 重置门
        h_candidate = tanh(W_xh @ x_t + W_hh @ (r_t * h_{t-1}))
        h_t = (1 - z_t) * h_{t-1} + z_t * h_candidate

    更新门 z_t 充当"梯度高速通道"：当 z_t ≈ 0 时，h_t = h_{t-1}
    （保留旧隐藏状态），因此 dh_t/dh_{t-1} = 1。这种恒等梯度流
    防止了梯度消失 —— 导数不会被权重矩阵相乘，
    而是直接通过。这就是门控机制的核心洞察。

    重置门 r_t 控制计算候选隐藏状态时使用多少过去的信息。
    当 r_t ≈ 0 时，网络忽略 h_{t-1}，仅从输入 x_t 开始。

    返回：(logits, new_hidden_state)
    """
    # 更新门：控制使用多少新状态 vs 旧状态
    z_input = linear(x, params['W_xz'])
    z_recurrent = linear(h_prev, params['W_hz'])
    z = [(z_i + z_r).sigmoid() for z_i, z_r in zip(z_input, z_recurrent)]

    # 重置门：控制候选状态使用多少前一状态
    r_input = linear(x, params['W_xr'])
    r_recurrent = linear(h_prev, params['W_hr'])
    r = [(r_i + r_r).sigmoid() for r_i, r_r in zip(r_input, r_recurrent)]

    # 候选隐藏状态：使用重置门控的前一状态计算
    # 逐元素乘法 (r_t * h_{t-1}) "重置"隐藏状态中
    # 与当前输入无关的分量。
    h_input = linear(x, params['W_xh'])
    h_reset = [r_i * h_i for r_i, h_i in zip(r, h_prev)]
    h_recurrent = linear(h_reset, params['W_hh'])
    h_candidate = [(h_i + h_r).tanh() for h_i, h_r in zip(h_input, h_recurrent)]

    # 在旧状态和候选状态之间插值：z_t 控制混合比例
    # 当 z_t = 0 时：h_t = h_{t-1}（保留旧状态，"忘记"新输入）
    # 当 z_t = 1 时：h_t = h_candidate（完全使用新输入更新）
    # 这种线性插值创建了梯度高速通道：dh_t/dh_{t-1}
    # 包含一个 (1 - z_t) 项，绕过了权重矩阵。
    h = [(1 - z_i) * h_prev_i + z_i * h_cand_i
         for z_i, h_prev_i, h_cand_i in zip(z, h_prev, h_candidate)]

    # 计算输出 logits
    logits = linear(h, params['W_hy'], params['b_y'])

    return logits, h


# === 训练函数 ===

def train_rnn(
    docs: list[str],
    unique_chars: list[str],
    forward_fn,
    params: dict,
    model_name: str
) -> tuple[float, list[float]]:
    """训练 RNN 模型（基础或 GRU）并跟踪梯度范数。

    Args:
        docs: 训练文档（名字）
        unique_chars: 词表（字符列表）
        forward_fn: vanilla_rnn_forward 或 gru_forward
        params: 模型参数（state_dict）
        model_name: "Vanilla RNN" 或 "GRU"（用于日志记录）

    Returns:
        (final_loss, gradient_norms_per_timestep)
    """
    BOS = len(unique_chars)
    VOCAB_SIZE_LOCAL = len(unique_chars) + 1

    # 将所有参数展平为单个列表供优化器使用
    param_list = []
    for key, val in params.items():
        if isinstance(val, list) and isinstance(val[0], Value):
            param_list.extend(val)
        elif isinstance(val, list) and isinstance(val[0], list):
            for row in val:
                param_list.extend(row)

    print(f"正在训练 {model_name}...")
    print(f"参数数量：{len(param_list):,}")

    final_loss_value = 0.0

    for step in range(NUM_STEPS):
        # 循环遍历数据集
        doc = docs[step % len(docs)]

        # 分词：[BOS, char_0, char_1, ..., char_n, BOS]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]

        # 截断到序列长度
        seq_len = min(SEQ_LEN, len(tokens) - 1)

        # 将隐藏状态初始化为零
        h = [Value(0.0) for _ in range(N_HIDDEN)]

        # 序列上的前向传播
        losses = []
        for pos in range(seq_len):
            # 对输入 Token 进行 one-hot 编码
            x_onehot = [Value(1.0 if i == tokens[pos] else 0.0) for i in range(VOCAB_SIZE_LOCAL)]

            # 单时间步前向传播
            logits, h = forward_fn(x_onehot, h, params)

            # 计算损失
            probs = softmax(logits)
            target = tokens[pos + 1]
            loss_t = -safe_log(probs[target])
            losses.append(loss_t)

        # 序列上的平均损失
        loss = (1.0 / seq_len) * sum(losses)

        # 反向传播（时间反向传播 - BPTT）
        loss.backward()

        # SGD 更新
        for param in param_list:
            param.data -= LEARNING_RATE * param.grad
            param.grad = 0.0

        final_loss_value = loss.data

        # 打印进度
        if (step + 1) % 200 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{NUM_STEPS} | 损失: {loss.data:.4f}")

    print(f"{model_name} 训练完成。最终损失: {final_loss_value:.4f}\n")

    # === 梯度范数跟踪 ===
    # 在一个长序列上测量梯度范数以演示梯度消失。
    # 短名字（约 6 个字符）不会显示出明显的梯度衰减，因为没有足够的
    # 时间步让指数衰减积累。我们拼接多个名字创建一个长度为 SEQ_LEN
    # 的序列以获得更清晰的演示。
    print(f"正在测量 {model_name} 的梯度范数...")

    # 通过拼接名字构建长 Token 序列直到达到 SEQ_LEN
    long_tokens = [BOS]
    for doc in docs:
        long_tokens.extend([unique_chars.index(ch) for ch in doc])
        long_tokens.append(BOS)
        if len(long_tokens) > SEQ_LEN:
            break
    seq_len = min(SEQ_LEN, len(long_tokens) - 1)

    # 在长序列上的前向传播
    h = [Value(0.0) for _ in range(N_HIDDEN)]
    hidden_states = []

    for pos in range(seq_len):
        x_onehot = [Value(1.0 if i == long_tokens[pos] else 0.0) for i in range(VOCAB_SIZE_LOCAL)]
        logits, h = forward_fn(x_onehot, h, params)
        hidden_states.append(h)

    # 仅在最后一个时间步计算损失：梯度必须全部回流经过 seq_len 个时间步。
    # 这是梯度消失最严重的场景 —— 损失信号必须穿越整个序列。
    probs = softmax(logits)
    target = long_tokens[seq_len]
    loss = -safe_log(probs[target])

    # 反向传播
    loss.backward()

    # 计算每个隐藏状态的 L2 梯度范数
    # ||dL/dh_t|| = sqrt(sum_i (dL/dh_t[i])^2)
    # 对于基础 RNN：期望随 t 减小（距损失更远）呈指数衰减
    # 对于 GRU：期望由于门控的梯度高速通道而范数更均匀
    gradient_norms = []
    for h_t in hidden_states:
        norm_sq = sum(h_i.grad ** 2 for h_i in h_t)
        norm = math.sqrt(norm_sq)
        gradient_norms.append(norm)

    # 打印梯度范数
    print(f"每个时间步的梯度范数（序列长度 {seq_len}）:")
    for t, norm in enumerate(gradient_norms):
        bar = "#" * min(50, int(norm * 100))
        print(f"  t={t:>2}: ||dL/dh_t|| = {norm:.6f}  {bar}")

    # 计算比率：首/末（衡量梯度向后衰减程度）
    # < 1 意味着梯度在时间上向后传播时消失（首 < 末）
    # 该比率越接近 0，梯度消失问题越严重。
    if gradient_norms[-1] > 1e-10:
        ratio = gradient_norms[0] / gradient_norms[-1]
    else:
        ratio = 0.0
    print(f"梯度范数比率（首/末）：{ratio:.6f}")
    print(f"  （< 0.01 = 严重消失，> 0.1 = 梯度高速通道活跃）\n")

    return final_loss_value, gradient_norms


# === 推理函数 ===

def generate_names(
    params: dict,
    forward_fn,
    unique_chars: list[str],
    num_samples: int = 10,
    model_name: str = "Model"
) -> list[str]:
    """从训练好的 RNN 模型生成名字。"""
    BOS = len(unique_chars)
    VOCAB_SIZE_LOCAL = len(unique_chars) + 1

    print(f"从 {model_name} 生成 {num_samples} 个样本:")

    samples = []
    for _ in range(num_samples):
        h = [Value(0.0) for _ in range(N_HIDDEN)]
        token_id = BOS
        generated = []

        for pos in range(SEQ_LEN):
            # 对当前 Token 进行 one-hot 编码
            x_onehot = [Value(1.0 if i == token_id else 0.0) for i in range(VOCAB_SIZE_LOCAL)]

            # 前向传播
            logits, h = forward_fn(x_onehot, h, params)

            # 从概率中采样
            probs = softmax(logits)
            token_id = random.choices(
                range(VOCAB_SIZE_LOCAL),
                weights=[p.data for p in probs]
            )[0]

            # 遇到 BOS（序列结束）则停止
            if token_id == BOS:
                break

            generated.append(unique_chars[token_id])

        name = ''.join(generated)
        samples.append(name)
        print(f"  {''.join(generated)}")

    print()
    return samples


# === 主程序 ===

if __name__ == "__main__":
    # -- 加载和准备数据 --
    print("正在加载数据...")
    all_docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(all_docs)

    # 使用一个小的训练子集，使每个名字在 500 步内被看到多次。
    # 200 个名字和 500 步意味着每个名字被看到约 2.5 次 ——
    # 足以学习字符级模式而无需数千次梯度步骤。
    docs = all_docs[:TRAIN_SIZE]

    # 从所有名字构建词表（以免遗漏任何字符）
    unique_chars = sorted(set(''.join(all_docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1

    print(f"已加载 {len(all_docs)} 个文档，在 {len(docs)} 个上训练")
    print(f"词表大小：{VOCAB_SIZE}（字符 + BOS Token）\n")

    # === 训练基础 RNN ===
    vanilla_params = init_vanilla_rnn_params()
    vanilla_loss, vanilla_grad_norms = train_rnn(
        docs, unique_chars, vanilla_rnn_forward, vanilla_params, "Vanilla RNN"
    )

    # === 训练 GRU ===
    gru_params = init_gru_params()
    gru_loss, gru_grad_norms = train_rnn(
        docs, unique_chars, gru_forward, gru_params, "GRU"
    )

    # === 对比表 ===
    print("=" * 70)
    print("对比：基础 RNN vs GRU")
    print("=" * 70)
    print(f"{'指标':<30} | {'基础 RNN':<15} | {'GRU':<15}")
    print("-" * 70)
    print(f"{'最终损失':<30} | {vanilla_loss:<15.4f} | {gru_loss:<15.4f}")

    # 梯度范数比率：首/末 衡量向后的梯度衰减
    # 较低的比率 = 更严重的梯度消失（梯度在向后传播时衰减更多）
    vanilla_ratio = vanilla_grad_norms[0] / vanilla_grad_norms[-1] if vanilla_grad_norms[-1] > 1e-10 else 0.0
    gru_ratio = gru_grad_norms[0] / gru_grad_norms[-1] if gru_grad_norms[-1] > 1e-10 else 0.0

    print(f"{'梯度范数比率':<30} | {vanilla_ratio:<15.6f} | {gru_ratio:<15.6f}")
    print(f"{'（首/末，越高越好）':<30} |                 |                ")
    print("-" * 70)

    # 差异为何重要
    print("\n梯度范数比率为何重要:")
    print("  基础 RNN：由于 W_hh 的反复相乘，梯度范数呈指数衰减。")
    print("            谱半径 < 1 导致梯度在时间上向后传播时消失。")
    print("  GRU：    更新门创建了 '梯度高速通道'，当 z_t ≈ 0 时")
    print("           dh_t/dh_{t-1} ≈ 1。这种恒等连接绕过了权重矩阵，")
    print("           在长序列上保持了梯度的幅度。\n")

    # === 推理 ===
    print("=" * 70)
    print("生成的样本")
    print("=" * 70)
    print()

    vanilla_samples = generate_names(
        vanilla_params, vanilla_rnn_forward, unique_chars, num_samples=10, model_name="Vanilla RNN"
    )

    gru_samples = generate_names(
        gru_params, gru_forward, unique_chars, num_samples=10, model_name="GRU"
    )

    # === 历史背景 ===
    print("=" * 70)
    print("历史脉络")
    print("=" * 70)
    print("  1990s: 引入基础 RNN —— 理论上很强大，但梯度在实践中消失，")
    print("         限制了其处理短序列（约 10 步）的能力。")
    print("  1997:  LSTM（长短期记忆）引入门控机制解决了梯度消失问题。")
    print("         成为序列建模的标准方法。")
    print("  2014:  GRU（门控循环单元）将 LSTM 的 3 个门简化为 2 个，")
    print("         以更少的参数和更快的训练速度实现了相近的性能。")
    print("  2017:  Transformer（Attention Is All You Need）完全取代了循环结构，")
    print("         使用注意力机制实现任意两个位置之间 O(1) 的路径长度。")
    print("  今天:  RNN 已基本成为历史，但门控原理（梯度的学习路由）")
    print("         在状态空间模型等现代架构中延续。")
