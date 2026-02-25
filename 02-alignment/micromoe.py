"""
混合专家（Mixture of Experts）：路由网络学习将每个 Token（词元）分派到专家 MLP 的一个子集，
在不按比例增加计算量的情况下扩展模型容量。
"""
# 参考文献：Shazeer et al., "Outrageously Large Neural Networks: The Sparsely-Gated
# Mixture-of-Experts Layer" (2017). https://arxiv.org/abs/1701.06538
# 另见：Fedus et al., "Switch Transformers: Scaling to Trillion Parameter Models with
# Simple and Efficient Sparsity" (2021). https://arxiv.org/abs/2101.03961
# 架构复用了 microgpt 的嵌入（Embedding）/ LM-head 模式（Radford et al., 2019），
# 将 Transformer 模块替换为路由式 MoE（混合专家）层。

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)


# === 常量与超参数（Parameter） ===

# 模型架构
N_EMBD = 8           # 嵌入（Embedding）维度 — 比 microgpt (16) 更小，因为 MoE（混合专家）
                      # 通过专家数量而非更宽的表示来增加容量
N_EXPERTS = 4        # 专家 MLP 数量
TOP_K = 2            # 每个 Token（词元）选择的专家数 — top-2 是 MoE 的标准选择；
                      # top-1（Switch Transformer）更简单但对路由错误的鲁棒性更低
EXPERT_HIDDEN = 16   # 每个专家 MLP 内部的隐藏层维度（N_EMBD 的 2 倍扩展）
BLOCK_SIZE = 12      # 上下文窗口长度

# 训练（Training）参数（Parameter）
LEARNING_RATE = 0.01
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8
NUM_STEPS = 800
AUX_LOSS_COEFF = 0.1  # 负载均衡辅助损失（Loss）的权重（Weight）— 控制语言模型质量
                       # 与均匀专家利用率之间的权衡。
                       # 太低：路由器坍缩到 1-2 个专家。太高：强制均匀路由，
                       # 阻止专家专业化。0.1 是标准起始值。

# 数据
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 要点：总共约 2,000 个参数（Parameter）。生产级 MoE 模型（Mixtral-8x7B、Switch-C）
# 在数百个专家中拥有数十亿参数。路由算法完全相同，只有专家大小和数量不同。
# 我们的 4 专家、top-2 设置涵盖了完整的动态特性：路由器训练（Training）、
# 负载均衡、专家专业化和稀疏激活。


# === 数据加载 ===

def load_data(url: str, filename: str) -> list[str]:
    """下载并解析训练（Training）语料库。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)

    with open(filename, "r") as f:
        docs = [line.strip() for line in f if line.strip()]

    return docs


# === 标量自动微分引擎 ===

class Value:
    """带有反向模式自动微分的标量值。

    每个前向操作记录其局部导数（dout/dinput）。backward() 按反向拓扑序重放
    计算图，通过链式法则累积梯度（Gradient）：
    dLoss/dx = 对所有路径求和（沿路径的局部梯度之积）。
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data: float, children: tuple = (), local_grads: tuple = ()) -> None:
        self.data = data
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

    def __neg__(self) -> Value: return self * -1
    def __radd__(self, other: float) -> Value: return self + other
    def __sub__(self, other: Value | float) -> Value: return self + (-other)
    def __rsub__(self, other: float) -> Value: return other + (-self)
    def __rmul__(self, other: float) -> Value: return self * other
    def __truediv__(self, other: Value | float) -> Value: return self * (other ** -1)
    def __rtruediv__(self, other: float) -> Value: return other * (self ** -1)

    def tanh(self) -> Value:
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t ** 2,))

    def exp(self) -> Value:
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self) -> Value:
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def relu(self) -> Value:
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def backward(self) -> None:
        """通过计算图的拓扑排序实现反向模式自动微分。"""
        topo: list[Value] = []
        visited: set[int] = set()

        def build_topo(v: Value) -> None:
            if id(v) not in visited:
                visited.add(id(v))
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


# --- 本脚本中自动微分的差异 ---
# 此 Value 类遵循规范接口（参见 docs/autograd-interface.md），无额外添加。
# 路由器使用 Value 对象进行自动微分。
# 专家 MLP 使用普通浮点数并手动计算梯度（Gradient）。
# 完整规范接口参见 docs/autograd-interface.md。

# 实现说明：专家使用普通浮点数（而非自动微分 Value 对象），以保证运行时的可处理性。
# 路由器使用标量自动微分，因为路由决策是 MoE（混合专家）的核心机制 —
# 梯度（Gradient）必须流经门控函数。
# 生产级 MoE 框架（Mixtral、Switch Transformer）对所有计算进行向量化；
# 我们拆分方法以保持在纯 Python 运行时约束内。


# === 参数（Parameter）初始化 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """初始化权重（Weight）矩阵 ~ N(0, std)。标准差 0.08 是为这个微型模型经验调优的；
    更大的模型使用 Xavier/Glorot 缩放（std = 1/sqrt(d_in)）。"""
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def make_float_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[float]]:
    """为专家 MLP 初始化普通浮点数权重（Weight）矩阵。"""
    return [[random.gauss(0, std) for _ in range(ncols)] for _ in range(nrows)]


def init_expert_weights() -> list[dict[str, list[list[float]]]]:
    """初始化 4 个独立的专家 MLP，每个都有自己的权重（Weight）。

    每个专家是一个 2 层 MLP：输入 (N_EMBD) -> 隐藏层 (EXPERT_HIDDEN) -> 输出 (N_EMBD)。
    专家以不同的随机权重开始，以便在训练（Training）过程中对不同的输入模式进行专业化。
    如果所有专家初始权重相同，路由器将没有理由偏好某个专家，
    对称性的打破将完全依赖于噪声。
    """
    experts = []
    for _ in range(N_EXPERTS):
        # w1: [EXPERT_HIDDEN, N_EMBD] 将输入投影到隐藏维度
        # w2: [N_EMBD, EXPERT_HIDDEN] 将隐藏层投影回嵌入（Embedding）维度
        expert = {
            'w1': make_float_matrix(EXPERT_HIDDEN, N_EMBD),
            'w2': make_float_matrix(N_EMBD, EXPERT_HIDDEN),
        }
        experts.append(expert)
    return experts


# === 核心操作 ===

def linear(x: list[Value], w: list[list[Value]]) -> list[Value]:
    """矩阵-向量乘法：y = W @ x。对于形状为 [n_out, n_in] 的 W 和形状为
    [n_in] 的 x，输出 y 的形状为 [n_out]，其中 y[i] = sum_j W[i,j] * x[j]。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def softmax(logits: list[Value]) -> list[Value]:
    """稳定 Softmax：在 exp 之前减去最大值以防止溢出。
    softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))"""
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm(x: list[Value]) -> list[Value]:
    """RMS 归一化：x / sqrt(mean(x^2) + eps)。
    比层归一化（Layer Normalization）更简单（无均值中心化、无可学习仿射变换）。用于 LLaMA、Gemma。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def safe_log(prob: Value) -> Value:
    """裁剪 log 以保证数值稳定性。防止 log(0) = -inf 破坏梯度（Gradient）传播。
    节点以 prob 作为子节点手动构建，使梯度能通过计算图反向流动（不因裁剪而断开）。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === 专家前向传播（普通浮点数） ===

def expert_forward_float(x: list[float], weights: dict[str, list[list[float]]]) -> list[float]:
    """单个专家 MLP 前向传播：x -> 隐藏层 (ReLU) -> 输出。全部使用普通浮点数。

    数学表达：hidden = ReLU(W1 @ x), output = W2 @ hidden
    这是一个标准的 2 层 MLP。每个专家学习不同的输入到输出的映射，
    因此 MoE（混合专家）层的容量是单个 MLP 的 4 倍 — 但每个 Token（词元）只激活 2 个专家，
    使计算量保持在单个专家的 2 倍（而非 4 倍）。
    """
    w1 = weights['w1']
    w2 = weights['w2']

    # 隐藏层：W1 @ x，使用 ReLU 激活
    hidden = [sum(w1[i][j] * x[j] for j in range(len(x))) for i in range(len(w1))]
    hidden = [max(0.0, h) for h in hidden]  # ReLU

    # 输出层：W2 @ hidden（投影回嵌入（Embedding）维度）
    output = [sum(w2[i][j] * hidden[j] for j in range(len(hidden))) for i in range(len(w2))]
    return output


def expert_backward_float(
    x: list[float],
    weights: dict[str, list[list[float]]],
    output_grads: list[float],
    lr: float,
) -> None:
    """单个专家 MLP 的手动梯度（Gradient）计算和权重（Weight）更新。

    当专家的输出被包装为 Value 对象并乘以路由器分数时，backward() 在这些 Value
    包装器上设置 .grad。我们将这些梯度提取为 output_grads，并手动通过专家的
    普通浮点数层传播它们。

    通过专家 MLP 的链式法则：
        d(loss)/d(w2[i][j]) = output_grads[i] * hidden[j]
        d(loss)/d(hidden[j]) = sum_i(output_grads[i] * w2[i][j]) * relu_grad(pre_relu[j])
        d(loss)/d(w1[i][j]) = hidden_grads[i] * x[j]

    这就是标准的反向传播（Backpropagation）— 与 Value 类自动化的算法相同，
    但在这里对普通浮点数专家权重手动执行。
    """
    w1 = weights['w1']
    w2 = weights['w2']

    # --- 重新计算前向传播以获取中间激活值 ---
    pre_relu = [sum(w1[i][j] * x[j] for j in range(len(x))) for i in range(len(w1))]
    hidden = [max(0.0, h) for h in pre_relu]

    # --- 通过 W2 反向传播：output = W2 @ hidden ---
    # d(loss)/d(w2[i][j]) = output_grads[i] * hidden[j]
    for i in range(len(w2)):
        for j in range(len(w2[i])):
            w2[i][j] -= lr * output_grads[i] * hidden[j]

    # --- 通过 ReLU 反向传播到隐藏层 ---
    # d(loss)/d(hidden[j]) = sum_i(output_grads[i] * w2[i][j])
    # d(loss)/d(pre_relu[j]) = d(loss)/d(hidden[j]) * (1 if pre_relu[j] > 0 else 0)
    hidden_grads = [0.0] * len(w1)
    for j in range(len(hidden)):
        for i in range(len(w2)):
            hidden_grads[j] += output_grads[i] * w2[i][j]
        # ReLU 梯度（Gradient）：预激活值为正则通过，否则为零
        if pre_relu[j] <= 0:
            hidden_grads[j] = 0.0

    # --- 通过 W1 反向传播：pre_relu = W1 @ x ---
    # d(loss)/d(w1[i][j]) = hidden_grads[i] * x[j]
    for i in range(len(w1)):
        for j in range(len(w1[i])):
            w1[i][j] -= lr * hidden_grads[i] * x[j]


# === MoE（混合专家）前向传播 ===

def moe_forward(
    token_id: int,
    pos_id: int,
    params: dict[str, list[list[Value]]],
    expert_weights: list[dict[str, list[list[float]]]],
) -> tuple[list[Value], list[Value], list[int], list[float]]:
    """单个 Token（词元）通过 MoE（混合专家）模型的前向传播。

    架构：
        1. 嵌入 Token（词元嵌入 + 位置嵌入（Embedding））
        2. RMS 归一化
        3. 路由器：线性投影到 N_EXPERTS 个分数，Softmax 得到概率
        4. 按路由器概率选择 top-K 个专家
        5. 运行选中的专家（普通浮点数），将输出包装为 Value 对象
        6. 使用路由器分数对专家输出进行加权求和
        7. LM head：投影到词汇表 logits

    返回值：
        logits：词汇表大小的 logit 向量（Value 对象）
        router_probs：完整的路由器概率分布（Value 对象，用于辅助损失（Loss））
        selected_experts：被选中的 top-K 专家索引
        x_float：作为普通浮点数的专家输入（缓存用于反向传播（Backpropagation））
    """
    # --- Token（词元）嵌入（Embedding） ---
    tok_emb = params['wte'][token_id]
    pos_emb = params['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    # --- 路由器：决定哪些专家处理此 Token ---
    # 路由器是一个简单的线性层加 Softmax。它将 Token 的表示映射为
    # 专家上的概率分布。
    # 数学表达：router_probs = softmax(W_router @ x)
    # 梯度（Gradient）通过此 Softmax 经由 Value 类流动，因此路由器
    # 能学习哪些专家最适合处理哪些 Token。
    router_logits = linear(x, params['w_router'])
    router_probs = softmax(router_logits)

    # --- Top-K 专家选择 ---
    # 选择路由器概率最高的 K 个专家。
    # 稀疏激活是 MoE 的核心特征：我们拥有 N_EXPERTS 数量的参数（Parameter），
    # 但每个 Token 只计算 TOP_K 个专家的前向传播。这就是 MoE 实现
    # "扩展容量而不扩展计算量"的方式。
    scored = [(router_probs[i].data, i) for i in range(N_EXPERTS)]
    scored.sort(reverse=True)
    selected_experts = [idx for _, idx in scored[:TOP_K]]

    # --- 重新归一化选中专家的分数 ---
    # 选择 top-K 后，将它们的概率重新归一化使和为 1。
    # 这确保加权组合被正确缩放，无论未选中专家占有多少概率质量。
    selected_scores = [router_probs[i] for i in selected_experts]
    score_sum = sum(s.data for s in selected_scores)
    if score_sum > 1e-10:
        norm_scores = [s / score_sum for s in selected_scores]
    else:
        norm_scores = [s for s in selected_scores]

    # --- 专家计算（普通浮点数） ---
    # 将基于 Value 的表示提取为普通浮点数，供专家 MLP 使用。
    # 专家计算完输出后，我们将结果包装回 Value 对象并乘以路由器分数 —
    # 这在自动微分路由器和普通浮点数专家之间建立了梯度（Gradient）桥梁。
    x_float = [v.data for v in x]

    # --- 专家输出的加权组合 ---
    # 数学表达：output = sum_i(score_i * expert_i(x))，i 遍历选中的专家
    # 每个选中的专家独立处理相同的输入，然后使用（重新归一化的）路由器概率
    # 作为权重（Weight）对它们的输出进行混合。
    combined = [Value(0.0)] * N_EMBD
    for k_idx, expert_idx in enumerate(selected_experts):
        expert_out = expert_forward_float(x_float, expert_weights[expert_idx])

        # 将专家输出包装为 Value 对象，使其与路由器分数（一个 Value）相乘时
        # 创建计算图节点。backward() 之后，Value 包装器累积
        # d(loss)/d(expert_output)，我们用它来手动更新专家权重。
        for j in range(N_EMBD):
            expert_val = Value(expert_out[j])
            combined[j] = combined[j] + norm_scores[k_idx] * expert_val

    # --- LM head：投影到词汇表 ---
    logits = linear(combined, params['lm_head'])
    return logits, router_probs, selected_experts, x_float


# === 负载均衡辅助损失（Loss） ===

def compute_aux_loss(
    expert_assignment_counts: list[int],
    router_prob_sums: list[float],
    total_tokens: int,
) -> Value:
    """计算当前训练（Training）步骤的负载均衡辅助损失（Loss）。

    如果没有此损失，路由器会坍缩：它学会将所有 Token（词元）发送到 1-2 个专家
    （训练早期碰巧产生稍低损失的那些）。未使用的专家永远不会收到梯度（Gradient），
    停留在随机初始化状态 — 这是一个正反馈循环，称为"专家坍缩"或"马太效应"。

    辅助损失通过乘以两个量来惩罚不均匀分布：
        f_i = 分配给专家 i 的 Token 比例（二值分配指标）
        P_i = 专家 i 的平均路由器概率（软的、连续的信号）

    数学表达：L_aux = N_EXPERTS * sum_i(f_i * P_i)

    为什么用乘积 f_i * P_i？如果专家 i 接收了很多 Token（f_i 高）且具有高平均
    概率（P_i 高），乘积就大，损失就会惩罚这种情况。
    当所有专家的 f_i = P_i = 1/N 时（均匀分布），损失取最小值。

    N_EXPERTS 缩放因子使损失量级在不同专家数量之间大致可比，
    因此 AUX_LOSS_COEFF 无需针对专家数量进行特定调优。
    """
    if total_tokens == 0:
        return Value(0.0)

    aux = Value(0.0)
    for i in range(N_EXPERTS):
        # f_i：路由到专家 i 的 Token（词元）比例
        f_i = expert_assignment_counts[i] / total_tokens
        # P_i：专家 i 在所有 Token 上的平均路由器概率
        p_i = router_prob_sums[i] / total_tokens
        # 乘积 f_i * P_i 惩罚那些既被频繁选中又获得高路由器概率的专家
        aux = aux + Value(f_i * p_i)

    return aux * N_EXPERTS


# === 训练（Training） ===

if __name__ == "__main__":
    start_time = time.time()

    # -- 加载并准备数据 --
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)

    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1

    print(f"已加载 {len(docs)} 篇文档")
    print(f"词汇表大小：{VOCAB_SIZE}")

    # === 初始化模型参数（Parameter） ===

    params: dict[str, list[list[Value]]] = {}

    # Token（词元）和位置嵌入（Embedding）（Value 对象）
    params['wte'] = make_matrix(VOCAB_SIZE, N_EMBD)
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)

    # 路由器：从嵌入空间到专家分数的线性投影
    # 形状：[N_EXPERTS, N_EMBD] — 每个专家一个分数
    params['w_router'] = make_matrix(N_EXPERTS, N_EMBD)

    # LM head：将 MoE（混合专家）输出投影到词汇表 logits
    params['lm_head'] = make_matrix(VOCAB_SIZE, N_EMBD)

    # 专家 MLP（普通浮点数 — 不被自动微分跟踪）
    expert_weights = init_expert_weights()

    # -- 统计参数（Parameter）数量用于架构概要 --
    router_params = N_EXPERTS * N_EMBD
    expert_params_each = EXPERT_HIDDEN * N_EMBD + N_EMBD * EXPERT_HIDDEN  # w1 + w2
    expert_params_total = expert_params_each * N_EXPERTS
    embd_params = VOCAB_SIZE * N_EMBD + BLOCK_SIZE * N_EMBD + VOCAB_SIZE * N_EMBD  # wte + wpe + lm_head

    print(f"\n=== MoE（混合专家）模型架构 ===")
    print(f"路由器参数：{router_params}（Value 类自动微分）")
    print(f"专家参数：{expert_params_each} x {N_EXPERTS} 个专家 = {expert_params_total}（普通浮点数）")
    print(f"嵌入参数：{embd_params}（Value 类自动微分）")
    print(f"总参数量：{router_params + expert_params_total + embd_params:,}")

    # -- 收集自动微分参数（Parameter）供 Adam 优化器（Optimizer）使用 --
    autograd_param_list: list[Value] = []
    for matrix in params.values():
        for row in matrix:
            autograd_param_list.extend(row)

    m_state = [0.0] * len(autograd_param_list)
    v_state = [0.0] * len(autograd_param_list)

    # -- 专家利用率跟踪 --
    # 跟踪所有 Token（词元）中哪些专家被选中，以检测坍缩。
    # 健康的 MoE 将 Token 大致均匀分配；坍缩意味着 1-2 个专家
    # 接收了绝大多数分配。
    cumulative_expert_counts = [0] * N_EXPERTS
    utilization_report_interval = 200

    # 用于报告的平滑损失（Loss）— 单步损失有噪声，因为每步只在单个文档上训练。
    # 指数移动平均（alpha=0.05）对约 20 步进行平滑，
    # 提供更准确的学习进度画面。
    smooth_lm_loss = 3.3  # 初始化为接近预期的起始损失值
    smooth_alpha = 0.05

    # === 训练（Training）循环 ===
    print(f"\n=== 训练 ===")

    for step in range(NUM_STEPS):
        doc = docs[step % len(docs)]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        # 每步跟踪，用于辅助损失（Loss）计算
        step_expert_counts = [0] * N_EXPERTS
        step_router_prob_sums = [0.0] * N_EXPERTS
        step_token_count = 0

        losses: list[Value] = []
        for pos in range(seq_len):
            input_token = tokens[pos]
            target_token = tokens[pos + 1]

            logits, router_probs, selected_experts, x_float = moe_forward(
                input_token, pos, params, expert_weights,
            )

            # 跟踪专家利用率
            for eidx in selected_experts:
                step_expert_counts[eidx] += 1
                cumulative_expert_counts[eidx] += 1

            # 跟踪路由器概率以计算辅助损失（Loss）
            for i in range(N_EXPERTS):
                step_router_prob_sums[i] += router_probs[i].data
            step_token_count += 1

            # 交叉熵损失（Loss）：-log P(target)
            probs = softmax(logits)
            loss_t = -safe_log(probs[target_token])
            losses.append(loss_t)

        # -- 计算总损失（Loss）：语言模型损失 + 辅助负载均衡损失 --
        lm_loss = (1.0 / seq_len) * sum(losses)
        aux_loss = compute_aux_loss(step_expert_counts, step_router_prob_sums, step_token_count)
        total_loss = lm_loss + AUX_LOSS_COEFF * aux_loss

        # -- 通过自动微分图进行反向传播（Backpropagation） --
        total_loss.backward()

        # -- 使用 Adam 更新自动微分参数（嵌入、路由器、LM head） --
        lr_t = LEARNING_RATE * (1 - step / NUM_STEPS)
        for i, param in enumerate(autograd_param_list):
            m_state[i] = BETA1 * m_state[i] + (1 - BETA1) * param.grad
            v_state[i] = BETA2 * v_state[i] + (1 - BETA2) * param.grad ** 2
            m_hat = m_state[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_state[i] / (1 - BETA2 ** (step + 1))
            param.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            param.grad = 0.0

        # -- 通过手动梯度（Gradient）计算更新专家权重（Weight） --
        # 自动微分无法到达专家权重（普通浮点数）。我们使用标准交叉熵梯度对
        # 每个 Token（词元）解析计算 d(loss)/d(expert_output)，
        # 然后手动通过每个专家 MLP 反向传播。
        #
        # 梯度路径：loss -> softmax -> logits -> lm_head -> combined -> score * expert_out
        # 交叉熵梯度 d(-log softmax(z)[t])/d(z[i]) = softmax(z)[i] - 1{i==t}
        # 是众所周知的，避免了昂贵的有限差分法。
        expert_lr = lr_t * 0.5  # 专家使用更低的学习率（Learning Rate）— SGD 比 Adam 噪声更大

        # 每步缓存一次 LM head 的浮点数形式（在所有位置上保持不变）
        lm_head_float = [[v.data for v in row] for row in params['lm_head']]

        for pos in range(seq_len):
            input_token = tokens[pos]
            target_token = tokens[pos + 1]

            # 重新运行部分前向传播以恢复路由决策和专家输入
            tok_emb = params['wte'][input_token]
            pos_emb = params['wpe'][pos]
            x = [t + p for t, p in zip(tok_emb, pos_emb)]
            x = rmsnorm(x)

            router_logits = linear(x, params['w_router'])
            router_probs_re = softmax(router_logits)
            scored = [(router_probs_re[i].data, i) for i in range(N_EXPERTS)]
            scored.sort(reverse=True)
            selected = [idx for _, idx in scored[:TOP_K]]

            selected_scores_data = [router_probs_re[i].data for i in selected]
            score_sum = sum(selected_scores_data)
            if score_sum > 1e-10:
                norm_score_data = [s / score_sum for s in selected_scores_data]
            else:
                norm_score_data = selected_scores_data

            x_float_re = [v.data for v in x]

            # 运行每个选中的专家并计算组合输出
            expert_outputs: dict[int, list[float]] = {}
            for eidx in selected:
                expert_outputs[eidx] = expert_forward_float(x_float_re, expert_weights[eidx])

            combined_float = [0.0] * N_EMBD
            for k_idx, eidx in enumerate(selected):
                for j in range(N_EMBD):
                    combined_float[j] += norm_score_data[k_idx] * expert_outputs[eidx][j]

            # 计算 softmax(logits) 以获得交叉熵梯度（Gradient）
            logits_float = [
                sum(lm_head_float[i][j] * combined_float[j] for j in range(N_EMBD))
                for i in range(VOCAB_SIZE)
            ]
            max_logit = max(logits_float)
            exp_logits = [math.exp(l - max_logit) for l in logits_float]
            sum_exp = sum(exp_logits)
            probs_float = [e / sum_exp for e in exp_logits]

            # d(loss)/d(logits[i]) = softmax(logits)[i] - 1{i == target}
            d_logits = [probs_float[i] - (1.0 if i == target_token else 0.0)
                        for i in range(VOCAB_SIZE)]

            # d(loss)/d(combined[j]) = sum_i d(loss)/d(logits[i]) * lm_head[i][j]
            d_combined = [0.0] * N_EMBD
            for j in range(N_EMBD):
                for i in range(VOCAB_SIZE):
                    d_combined[j] += d_logits[i] * lm_head_float[i][j]
                d_combined[j] /= seq_len  # 缩放以匹配平均化的语言模型损失（Loss）

            # 通过加权组合的链式法则：d(loss)/d(expert_out) = d_combined * score
            for k_idx, eidx in enumerate(selected):
                d_expert_out = [d_combined[j] * norm_score_data[k_idx] for j in range(N_EMBD)]
                expert_backward_float(
                    x_float_re, expert_weights[eidx], d_expert_out, expert_lr,
                )

        # -- 更新平滑损失（Loss） --
        smooth_lm_loss = smooth_alpha * lm_loss.data + (1 - smooth_alpha) * smooth_lm_loss

        # -- 日志输出 --
        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{NUM_STEPS} | 语言模型损失: {lm_loss.data:.4f} "
                  f"(平滑: {smooth_lm_loss:.4f}) | 辅助损失: {aux_loss.data:.4f} | "
                  f"总损失: {total_loss.data:.4f}")

        if (step + 1) % utilization_report_interval == 0:
            total_assignments = sum(cumulative_expert_counts)
            if total_assignments > 0:
                pcts = [100 * c / total_assignments for c in cumulative_expert_counts]
                pct_str = " ".join(f"E{i}={pcts[i]:.0f}%" for i in range(N_EXPERTS))
                print(f"  步骤 {step + 1:>4}: {pct_str}")

    elapsed_train = time.time() - start_time
    print(f"\n训练完成。平滑语言模型损失：{smooth_lm_loss:.4f}")
    print(f"训练耗时：{elapsed_train:.1f}s")

    # === 专家分析 ===
    print(f"\n=== 专家分析 ===")
    total_assignments = sum(cumulative_expert_counts)
    print("最终专家利用率：")
    all_above_threshold = True
    for i in range(N_EXPERTS):
        pct = 100 * cumulative_expert_counts[i] / total_assignments if total_assignments > 0 else 0
        print(f"  专家 {i}：{pct:.1f}% 的 Token")
        if pct < 10.0:
            all_above_threshold = False

    if all_above_threshold:
        print("\n所有专家接收 >10% 的 Token（无坍缩）")
    else:
        print("\n警告：检测到专家坍缩 — 部分专家低于 10%")

    print(f"负载均衡损失：{aux_loss.data:.4f}")

    # === 生成 ===
    TEMPERATURE = 0.7
    NUM_SAMPLES = 15

    print(f"\n=== 生成 ===")
    print(f"生成 {NUM_SAMPLES} 个样本（temperature={TEMPERATURE}）：\n")

    for sample_idx in range(NUM_SAMPLES):
        token_id = BOS
        generated: list[str] = []
        experts_used: set[int] = set()

        for pos in range(BLOCK_SIZE):
            # 生成阶段的前向传播（不需要梯度跟踪，
            # 但为了一致性复用同一函数）
            logits, router_probs, selected, _ = moe_forward(
                token_id, pos, params, expert_weights,
            )
            experts_used.update(selected)

            # 温度缩放采样
            scaled_logits = [logit / TEMPERATURE for logit in logits]
            probs = softmax(scaled_logits)

            token_id = random.choices(
                range(VOCAB_SIZE), weights=[p.data for p in probs]
            )[0]

            if token_id == BOS:
                break
            generated.append(unique_chars[token_id])

        name = ''.join(generated)
        experts_str = ','.join(str(e) for e in sorted(experts_used))
        print(f"  {sample_idx + 1:>2}. {name}（使用的专家：{experts_str}）")

    elapsed_total = time.time() - start_time
    print(f"\n总运行时间：{elapsed_total:.1f}s")
