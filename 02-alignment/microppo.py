"""
完整的 RLHF（基于人类反馈的强化学习）循环：预训练语言模型，在人类偏好数据上训练奖励模型，
然后使用 PPO（近端策略优化）优化策略 ── 全部在一个文件中从零实现。
"""
# 参考文献：Schulman et al., "Proximal Policy Optimization Algorithms" (2017).
# https://arxiv.org/abs/1707.06347
# 另见：Ouyang et al., "Training language models to follow instructions with human
# feedback" (InstructGPT, 2022). https://arxiv.org/abs/2203.02155
# 架构复用了 microgpt 的模式 (Radford et al., 2019)，但使用了更小的模型
# (n_embd=8) 以在运行时间限制内容纳三模型 RLHF 流水线。

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 策略模型架构 ── 比 microgpt 更小，以在 7 分钟运行时间预算内适配三模型流水线。
# 架构完全相同（注意力机制、MLP、残差连接）；仅缩小了维度。
N_EMBD = 8          # 嵌入（Embedding）维度（microgpt 中为 16）
N_HEAD = 2          # 注意力头数（microgpt 中为 4）
N_LAYER = 1         # Transformer 块数
BLOCK_SIZE = 12     # 上下文窗口（microgpt 中为 16）── 更短，因为名字通常为 3-8 个字符
HEAD_DIM = N_EMBD // N_HEAD  # 每个头 4 个维度

# 预训练参数
PRETRAIN_LR = 0.01
PRETRAIN_STEPS = 500
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8

# 奖励模型参数
REWARD_HIDDEN = 32       # 隐藏层宽度
REWARD_LR = 0.01         # SGD 学习率（Learning Rate）
REWARD_STEPS = 400        # 训练迭代次数
REWARD_MARGIN = 1.0       # 排序损失间隔 ── 强制偏好/拒绝样本之间有明确分离

# PPO 参数
PPO_CLIP_EPS = 0.2       # 裁剪 epsilon ── 限制策略比率的偏离程度
KL_COEFF = 0.5           # KL 惩罚系数 ── 比典型值（0.01-0.1）更高，因为我们的
                         # 微型模型和合成奖励容易发生模式崩塌
PPO_STEPS = 100          # PPO 优化步数（较少以防止过度优化）
BATCH_SIZE = 4           # 每个 PPO 步骤生成的补全数
MAX_GEN_LEN = 8          # 最大生成长度
MIN_GEN_LEN = 2          # 最小生成长度 ── 惩罚退化的空输出
PPO_LR = 0.0005          # 低于预训练学习率以防止灾难性遗忘
VALUE_LR = 0.01          # 价值函数学习率

# 数据参数
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 实现说明：奖励模型和价值函数使用普通浮点数（而非自动微分 Value 对象）以保证运行时
# 效率。策略模型使用标量自动微分，因为 PPO 梯度（Gradient）必须流经策略的生成过程。
# 生产级 RLHF（InstructGPT、ChatGPT）在 GPU 上对所有三个模型进行向量化运算；
# 我们拆分实现方式以在纯 Python 运行时间约束内完成，同时保留完整的 PPO 算法。


# === 数据加载 ===

def load_data(url: str, filename: str) -> list[str]:
    """下载并解析训练语料。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)

    with open(filename, "r") as f:
        docs = [line.strip() for line in f if line.strip()]

    return docs


# === 标量自动微分引擎 ===

class Value:
    """支持反向模式自动微分的标量值。

    每次前向运算记录其局部导数（dout/dinput）。backward() 按逆拓扑序回溯计算图，
    通过链式法则累积梯度：dLoss/dx = 所有路径上局部梯度乘积之和。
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

    def clip(self, low: float, high: float) -> Value:
        """将值裁剪到 [low, high] 范围。在范围内时梯度正常传递，裁剪时梯度为零。
        用于 PPO 比率裁剪：裁剪后的代理目标通过钳制概率比率来防止灾难性的大幅策略更新。
        当比率在 [1-eps, 1+eps] 内时，梯度正常流动；被裁剪时梯度归零 ──
        这就是 PPO 中的"近端"约束。"""
        clamped = max(low, min(high, self.data))
        grad = 1.0 if low < self.data < high else 0.0
        return Value(clamped, (self,), (grad,))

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
# 本 Value 类遵循规范接口（见 docs/autograd-interface.md），
# 并增加了以下方法：
# - clip()：用于 PPO 比率裁剪（钳制值，在范围内传递梯度）
# 完整规范接口见 docs/autograd-interface.md。


# === 参数初始化（策略模型 ── Value 类）===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """初始化权重矩阵 ~ N(0, std)。较小的 std 防止微型模型中的激活值爆炸，
    因为 Xavier 缩放（1/sqrt(d_in)）会给出 std=0.35。"""
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def init_policy_params(vocab_size: int) -> dict[str, list[list[Value]]]:
    """初始化所有策略模型参数：嵌入、注意力机制、MLP、语言模型头。"""
    params: dict[str, list[list[Value]]] = {}

    params['wte'] = make_matrix(vocab_size, N_EMBD)
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)

    for layer_idx in range(N_LAYER):
        params[f'layer{layer_idx}.attn_wq'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wk'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wv'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wo'] = make_matrix(N_EMBD, N_EMBD)
        # MLP：先扩展 4 倍再收缩（标准 GPT 前馈网络）
        params[f'layer{layer_idx}.mlp_fc1'] = make_matrix(4 * N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.mlp_fc2'] = make_matrix(N_EMBD, 4 * N_EMBD)

    params['lm_head'] = make_matrix(vocab_size, N_EMBD)

    return params


def flatten_params(params: dict[str, list[list[Value]]]) -> list[Value]:
    """将参数字典中的所有 Value 对象收集到一个扁平列表中。"""
    return [p for matrix in params.values() for row in matrix for p in row]


# === 核心运算（策略模型 ── Value 类）===

def linear(x: list[Value], w: list[list[Value]]) -> list[Value]:
    """矩阵-向量乘法：y = W @ x。形状：[n_out, n_in] @ [n_in] -> [n_out]。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def softmax(logits: list[Value]) -> list[Value]:
    """稳定 Softmax：在 exp 之前减去最大值以防止溢出。
    softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))"""
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm(x: list[Value]) -> list[Value]:
    """RMS 归一化：x / sqrt(mean(x^2) + eps)。比 LayerNorm 更简单。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def safe_log(prob: Value) -> Value:
    """裁剪后的 log 以保证数值稳定性。防止 log(0) = -inf。手动构建节点并将
    prob 作为子节点，使梯度能够流经计算图。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === 策略模型前向传播 ===

def policy_forward(
    token_id: int,
    pos_id: int,
    keys: list[list[list[Value]]],
    values: list[list[list[Value]]],
    params: dict[str, list[list[Value]]],
) -> list[Value]:
    """策略 GPT 的单 Token（词元）前向传播。返回词汇表上的 logits。

    结构上与 microgpt 的前向传播完全相同，但维度更小（n_embd=8, n_head=2）。
    KV 缓存增量构建，因此因果掩码是隐式的：在位置 t，仅存在位置 0..t 的键/值。
    """
    tok_emb = params['wte'][token_id]
    pos_emb = params['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for layer_idx in range(N_LAYER):
        x_residual = x
        x = rmsnorm(x)

        q = linear(x, params[f'layer{layer_idx}.attn_wq'])
        k = linear(x, params[f'layer{layer_idx}.attn_wk'])
        v = linear(x, params[f'layer{layer_idx}.attn_wv'])

        keys[layer_idx].append(k)
        values[layer_idx].append(v)

        x_attn: list[Value] = []
        for head in range(N_HEAD):
            hs = head * HEAD_DIM

            q_head = q[hs : hs + HEAD_DIM]
            k_head = [k_t[hs : hs + HEAD_DIM] for k_t in keys[layer_idx]]
            v_head = [v_t[hs : hs + HEAD_DIM] for v_t in values[layer_idx]]

            # 缩放点积注意力：score = (q . k) / sqrt(d_head)
            attn_logits = [
                sum(q_head[j] * k_head[t][j] for j in range(HEAD_DIM)) / (HEAD_DIM ** 0.5)
                for t in range(len(k_head))
            ]
            attn_weights = softmax(attn_logits)

            head_output = [
                sum(attn_weights[t] * v_head[t][j] for t in range(len(v_head)))
                for j in range(HEAD_DIM)
            ]
            x_attn.extend(head_output)

        x = linear(x_attn, params[f'layer{layer_idx}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x

        # MLP：扩展、ReLU、收缩
        x = rmsnorm(x)
        x = linear(x, params[f'layer{layer_idx}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, params[f'layer{layer_idx}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    return linear(x, params['lm_head'])


# === 奖励模型（普通浮点数 ── 无自动微分）===
# 奖励模型是一个简单的 MLP，用于对字符序列打分。它使用普通浮点数数组，因为它在 PPO
# 循环之前独立训练（使用手动 SGD 的成对排序损失），因此不需要自动微分的开销。生产级
# 奖励模型是大型 Transformer；这个 MLP 在玩具规模上捕获了相同的偏好学习机制。

def init_reward_model(d_in: int) -> dict[str, list[list[float]]]:
    """初始化奖励模型：2 层 MLP，将特征向量映射为标量。"""
    params: dict[str, list[list[float]]] = {}
    # 隐藏层：d_in -> REWARD_HIDDEN
    params['w1'] = [[random.gauss(0, 0.1) for _ in range(d_in)] for _ in range(REWARD_HIDDEN)]
    params['b1'] = [[0.0] for _ in range(REWARD_HIDDEN)]
    # 输出层：REWARD_HIDDEN -> 1
    params['w2'] = [[random.gauss(0, 0.1) for _ in range(REWARD_HIDDEN)]]
    params['b2'] = [[0.0]]
    return params


def reward_forward(features: list[float], params: dict[str, list[list[float]]]) -> float:
    """奖励 MLP 的前向传播。返回标量奖励分数。

    架构：输入 -> 线性层 -> ReLU -> 线性层 -> 标量
    输入是编码字符频率和序列长度的特征向量。这会丢失顺序信息，但能以最少的参数
    捕获偏好信号（名字长度、字符分布）。
    """
    # 带 ReLU 的隐藏层
    hidden = []
    for i in range(REWARD_HIDDEN):
        h = sum(params['w1'][i][j] * features[j] for j in range(len(features))) + params['b1'][i][0]
        hidden.append(max(0.0, h))  # ReLU

    # 输出层：标量
    score = sum(params['w2'][0][j] * hidden[j] for j in range(REWARD_HIDDEN)) + params['b2'][0][0]
    return score


def sequence_to_features(token_ids: list[int], vocab_size: int) -> list[float]:
    """将 Token ID 序列转换为奖励/价值模型的特征向量。

    特征：归一化字符计数（vocab_size 维）+ 归一化长度（1 维）。
    长度特征至关重要：我们的偏好信号基于名字长度（偏好 4-7 个字符），因此奖励模型
    需要显式访问该信息。我们使用固定常数（而非序列长度）归一化计数，使较长序列具有
    更大的特征量级，从而在字符特征中也保留长度信号。
    """
    features = [0.0] * (vocab_size + 1)  # +1 用于长度特征
    for tid in token_ids:
        if 0 <= tid < vocab_size:
            features[tid] += 1.0
    # 将字符计数缩放到大约 [0, 1] 的每字符范围
    for i in range(vocab_size):
        features[i] /= 10.0
    # 长度特征：归一化到 [0, 1]（实际名字最长约 10 个字符）
    features[vocab_size] = len(token_ids) / 10.0
    return features


def reward_backward(
    features_chosen: list[float],
    features_rejected: list[float],
    params: dict[str, list[list[float]]],
    lr: float,
) -> float:
    """使用手动 SGD 执行一步成对排序损失。

    数学公式：loss = max(0, margin - (reward_chosen - reward_rejected))
    该铰链损失（Hinge Loss）推动奖励模型对偏好序列的打分比拒绝序列至少高出 `margin`。
    这与 InstructGPT 中训练奖励模型使用的目标相同，是完整 Bradley-Terry 框架的简化版本。

    梯度通过链式法则手动计算，因为奖励模型使用普通浮点数（非自动微分 Value 对象）。
    """
    d_in = len(features_chosen)

    # 偏好样本的前向传播
    hidden_c = []
    pre_relu_c = []
    for i in range(REWARD_HIDDEN):
        h = sum(params['w1'][i][j] * features_chosen[j] for j in range(d_in)) + params['b1'][i][0]
        pre_relu_c.append(h)
        hidden_c.append(max(0.0, h))  # ReLU
    score_c = sum(params['w2'][0][j] * hidden_c[j] for j in range(REWARD_HIDDEN)) + params['b2'][0][0]

    # 拒绝样本的前向传播
    hidden_r = []
    pre_relu_r = []
    for i in range(REWARD_HIDDEN):
        h = sum(params['w1'][i][j] * features_rejected[j] for j in range(d_in)) + params['b1'][i][0]
        pre_relu_r.append(h)
        hidden_r.append(max(0.0, h))  # ReLU
    score_r = sum(params['w2'][0][j] * hidden_r[j] for j in range(REWARD_HIDDEN)) + params['b2'][0][0]

    # 铰链损失：max(0, margin - (score_chosen - score_rejected))
    diff = score_c - score_r
    loss = max(0.0, REWARD_MARGIN - diff)

    if loss <= 0.0:
        # 间隔已满足 ── 无梯度，无需更新
        return loss

    # 反向传播（Backpropagation）：d_loss/d_diff = -1（因为当激活时 loss = margin - diff）
    # d_diff/d_score_c = 1, d_diff/d_score_r = -1
    d_score_c = -1.0  # d_loss/d_score_c
    d_score_r = 1.0   # d_loss/d_score_r

    # 梯度通过输出层
    d_hidden_c = [params['w2'][0][j] * d_score_c for j in range(REWARD_HIDDEN)]
    d_hidden_r = [params['w2'][0][j] * d_score_r for j in range(REWARD_HIDDEN)]

    # 更新输出层权重
    for j in range(REWARD_HIDDEN):
        params['w2'][0][j] -= lr * (hidden_c[j] * d_score_c + hidden_r[j] * d_score_r)
    params['b2'][0][0] -= lr * (d_score_c + d_score_r)

    # 梯度通过 ReLU 和隐藏层
    for i in range(REWARD_HIDDEN):
        relu_grad_c = 1.0 if pre_relu_c[i] > 0 else 0.0
        relu_grad_r = 1.0 if pre_relu_r[i] > 0 else 0.0
        d_pre_c = d_hidden_c[i] * relu_grad_c
        d_pre_r = d_hidden_r[i] * relu_grad_r

        for j in range(d_in):
            params['w1'][i][j] -= lr * (d_pre_c * features_chosen[j] + d_pre_r * features_rejected[j])
        params['b1'][i][0] -= lr * (d_pre_c + d_pre_r)

    return loss


def score_completion(token_ids: list[int], vocab_size: int,
                     reward_params: dict[str, list[list[float]]]) -> float:
    """使用奖励模型对补全进行评分，带归一化。

    奖励模型的原始输出以零为中心，但尺度未知。我们应用简单的归一化：平移使训练分布
    序列上的平均奖励大致为零，并缩放到单位方差。这在奖励模型训练后一次性预计算
    （见第二阶段的校准步骤）。

    标注：生产级 RLHF 系统维护奖励模型输出的运行统计量并在线归一化奖励。
    我们的静态校准以更少的运行时开销捕获了相同的机制。
    """
    features = sequence_to_features(token_ids, vocab_size)
    return reward_forward(features, reward_params)


# === 价值函数（普通浮点数 ── 无自动微分）===
# 价值函数预测给定序列的期望奖励。它在优势计算中作为基线：advantage = reward - value_baseline。
# 没有该基线，策略梯度将具有高方差（每个奖励信号被视为同等重要），使 PPO 优化不稳定。
# 标注：生产级 RLHF 使用 GAE（广义优势估计）配合更深的价值网络。
# 我们的单线性层捕获了核心的方差减少机制。

def init_value_function(d_in: int) -> dict[str, list[float]]:
    """初始化价值函数：将特征映射为标量的线性层。"""
    params: dict[str, list[float]] = {}
    params['w'] = [random.gauss(0, 0.01) for _ in range(d_in)]
    params['b'] = [0.0]
    return params


def value_forward(features: list[float], params: dict[str, list[float]]) -> float:
    """价值函数前向传播：简单的点积 + 偏置（Bias）。"""
    return sum(params['w'][j] * features[j] for j in range(len(features))) + params['b'][0]


def value_update(
    features: list[float],
    target: float,
    params: dict[str, list[float]],
    lr: float,
) -> float:
    """使用 MSE 损失更新价值函数：(predicted - target)^2。

    手动 SGD：d_loss/d_w[j] = 2 * (pred - target) * features[j]
    """
    pred = value_forward(features, params)
    error = pred - target
    mse = error ** 2

    # 带梯度裁剪的 SGD 更新以保证稳定性
    grad_scale = min(1.0, 1.0 / (abs(error) + 1e-8))
    for j in range(len(features)):
        params['w'][j] -= lr * 2.0 * error * features[j] * grad_scale
    params['b'][0] -= lr * 2.0 * error * grad_scale

    return mse


# === 生成与对数概率工具函数 ===

def generate_completion(
    params: dict[str, list[list[Value]]],
    bos: int,
    vocab_size: int,
    max_len: int,
    temperature: float = 0.8,
) -> list[int]:
    """使用温度采样从策略模型生成 Token 序列。

    返回生成的 Token ID（不含 BOS 前缀）。此函数不构建自动微分计算图 ──
    采样时使用 .data，这是正确的，因为我们只需要生成的 Token，不需要通过生成过程的梯度。
    """
    keys = [[] for _ in range(N_LAYER)]
    vals = [[] for _ in range(N_LAYER)]
    token_id = bos
    generated: list[int] = []

    for pos in range(max_len):
        logits = policy_forward(token_id, pos, keys, vals, params)
        # 温度采样：较低的 T = 更贪婪，较高的 T = 更多探索
        scaled = [logit / temperature for logit in logits]
        probs = softmax(scaled)
        token_id = random.choices(
            range(vocab_size), weights=[p.data for p in probs]
        )[0]
        if token_id == bos:
            break
        generated.append(token_id)

    return generated


def compute_log_probs_detached(
    token_ids: list[int],
    bos: int,
    params: dict[str, list[list[Value]]],
) -> float:
    """计算序列在策略下的总对数概率（无自动微分计算图）。

    用于在每次 PPO 更新前存储"旧"对数概率。这些成为重要性采样比率的分母：
    ratio = pi_new(a|s) / pi_old(a|s)。
    使用 .data 避免构建自动微分计算图，因为我们只需要标量值。
    """
    keys = [[] for _ in range(N_LAYER)]
    vals = [[] for _ in range(N_LAYER)]
    full_seq = [bos] + token_ids
    total_logp = 0.0

    for pos in range(len(token_ids)):
        logits = policy_forward(full_seq[pos], pos, keys, vals, params)
        # 稳定 log-softmax：log(softmax(x_i)) = x_i - max(x) - log(sum(exp(x_j - max(x))))
        logit_data = [l.data for l in logits]
        max_l = max(logit_data)
        exp_sum = sum(math.exp(l - max_l) for l in logit_data)
        log_prob = logit_data[full_seq[pos + 1]] - max_l - math.log(exp_sum)
        total_logp += log_prob

    return total_logp


def compute_log_probs_autograd(
    token_ids: list[int],
    bos: int,
    params: dict[str, list[list[Value]]],
) -> Value:
    """计算序列的总对数概率，带自动微分计算图。

    这是 PPO 更新内部使用的高开销版本。必须构建自动微分计算图，因为 PPO 需要
    代理目标相对于策略参数的梯度。比率 exp(log_pi_new - log_pi_old) 流经此计算。
    """
    keys = [[] for _ in range(N_LAYER)]
    vals = [[] for _ in range(N_LAYER)]
    full_seq = [bos] + token_ids
    total_logp: Value = Value(0.0)

    for pos in range(len(token_ids)):
        logits = policy_forward(full_seq[pos], pos, keys, vals, params)
        probs = softmax(logits)
        total_logp = total_logp + safe_log(probs[full_seq[pos + 1]])

    return total_logp


# === 训练 ===

if __name__ == "__main__":
    start_time = time.time()

    # -- 准备词汇表和数据 --
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)

    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1
    print(f"词汇表大小：{VOCAB_SIZE}")

    # === 第一阶段：预训练策略模型 ===
    print("\n=== 第一阶段：预训练策略模型 ===")
    policy_params = init_policy_params(VOCAB_SIZE)
    policy_param_list = flatten_params(policy_params)
    print(f"策略参数：{len(policy_param_list):,}（Value 类自动微分）")

    # 策略预训练的 Adam 优化器状态
    m_pre = [0.0] * len(policy_param_list)
    v_pre = [0.0] * len(policy_param_list)

    for step in range(PRETRAIN_STEPS):
        doc = docs[step % len(docs)]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        keys = [[] for _ in range(N_LAYER)]
        vals = [[] for _ in range(N_LAYER)]

        losses: list[Value] = []
        for pos in range(seq_len):
            logits = policy_forward(tokens[pos], pos, keys, vals, policy_params)
            probs = softmax(logits)
            losses.append(-safe_log(probs[tokens[pos + 1]]))

        loss = (1.0 / seq_len) * sum(losses)
        loss.backward()

        # Adam 带线性学习率衰减
        lr_t = PRETRAIN_LR * (1 - step / PRETRAIN_STEPS)
        for i, p in enumerate(policy_param_list):
            m_pre[i] = BETA1 * m_pre[i] + (1 - BETA1) * p.grad
            v_pre[i] = BETA2 * v_pre[i] + (1 - BETA2) * p.grad ** 2
            m_hat = m_pre[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_pre[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{PRETRAIN_STEPS} | 损失：{loss.data:.4f}")

    print(f"预训练完成。最终损失：{loss.data:.4f}")

    # 存储参考策略参数用于 KL 惩罚。参考模型是预训练结束时的策略 ── 一个冻结的快照。
    # 在生产级 RLHF 中，这将是模型的一份独立副本。这里我们将参数值存储为普通浮点数，
    # 并在计算参考对数概率时临时替换。
    ref_param_data: dict[str, list[list[float]]] = {}
    for key, matrix in policy_params.items():
        ref_param_data[key] = [[v.data for v in row] for row in matrix]

    def compute_ref_log_probs(token_ids: list[int]) -> float:
        """计算冻结参考策略下的对数概率。

        临时将策略参数替换为参考值，计算对数概率（分离模式 ── 无自动微分），
        然后恢复当前参数。这避免了存储第二个完整模型。生产级 RLHF 将两个模型都保存在
        内存中；我们以计算换内存，因为标量自动微分对象开销较大。
        """
        # 保存当前参数，加载参考参数
        current_data: dict[str, list[list[float]]] = {}
        for key, matrix in policy_params.items():
            current_data[key] = [[v.data for v in row] for row in matrix]
            for r, row in enumerate(matrix):
                for c, v in enumerate(row):
                    v.data = ref_param_data[key][r][c]

        logp = compute_log_probs_detached(token_ids, BOS, policy_params)

        # 恢复当前参数
        for key, matrix in policy_params.items():
            for r, row in enumerate(matrix):
                for c, v in enumerate(row):
                    v.data = current_data[key][r][c]

        return logp

    # === 第二阶段：训练奖励模型 ===
    print("\n=== 第二阶段：训练奖励模型 ===")

    d_features = VOCAB_SIZE + 1  # 字符特征 + 长度特征
    reward_params = init_reward_model(d_features)
    reward_param_count = REWARD_HIDDEN * d_features + REWARD_HIDDEN + REWARD_HIDDEN + 1
    print(f"奖励模型参数：{reward_param_count}（普通浮点数）")

    # 从 names.txt 创建合成偏好对。
    # "偏好" = 4-7 个字符的名字（格式良好、可发音的名字）。
    # "拒绝" = 1-3 个字符的名字（太短）或 8+ 个字符的名字（太长）。
    # 该合成信号模拟偏好中等长度名字的人类标注者。
    # 3/8 的边界（而非 2/10）为奖励模型提供了关于偏好范围的清晰信号。
    # 真实的 RLHF 收集人类比较；我们使用这种启发式方法来演示相同的算法流水线。
    chosen_names: list[str] = []
    rejected_names: list[str] = []
    for name in docs:
        if 4 <= len(name) <= 7:
            chosen_names.append(name)
        elif len(name) <= 3 or len(name) >= 8:
            rejected_names.append(name)

    random.shuffle(chosen_names)
    random.shuffle(rejected_names)

    # 通过配对偏好和拒绝列表创建偏好对
    n_pairs = min(200, len(chosen_names), len(rejected_names))
    preference_pairs: list[tuple[str, str]] = [
        (chosen_names[i], rejected_names[i]) for i in range(n_pairs)
    ]
    print(f"已创建 {n_pairs} 个偏好对")

    # 留出 20% 用于评估
    split = int(0.8 * n_pairs)
    train_pairs = preference_pairs[:split]
    eval_pairs = preference_pairs[split:]

    for step in range(REWARD_STEPS):
        pair = train_pairs[step % len(train_pairs)]
        chosen_tokens = [unique_chars.index(ch) for ch in pair[0]]
        rejected_tokens = [unique_chars.index(ch) for ch in pair[1]]

        feat_c = sequence_to_features(chosen_tokens, VOCAB_SIZE)
        feat_r = sequence_to_features(rejected_tokens, VOCAB_SIZE)

        rloss = reward_backward(feat_c, feat_r, reward_params, REWARD_LR)

        if (step + 1) % 100 == 0 or step == 0:
            correct = 0
            for ep in eval_pairs:
                c_tok = [unique_chars.index(ch) for ch in ep[0]]
                r_tok = [unique_chars.index(ch) for ch in ep[1]]
                sc = reward_forward(sequence_to_features(c_tok, VOCAB_SIZE), reward_params)
                sr = reward_forward(sequence_to_features(r_tok, VOCAB_SIZE), reward_params)
                if sc > sr:
                    correct += 1
            acc = 100.0 * correct / len(eval_pairs)
            print(f"  步骤 {step + 1:>4}/{REWARD_STEPS} | 排序损失：{rloss:.4f} | 准确率：{acc:.1f}%")

    # 奖励模型最终准确率
    correct = 0
    for ep in eval_pairs:
        c_tok = [unique_chars.index(ch) for ch in ep[0]]
        r_tok = [unique_chars.index(ch) for ch in ep[1]]
        sc = reward_forward(sequence_to_features(c_tok, VOCAB_SIZE), reward_params)
        sr = reward_forward(sequence_to_features(r_tok, VOCAB_SIZE), reward_params)
        if sc > sr:
            correct += 1
    final_acc = 100.0 * correct / len(eval_pairs)
    print(f"奖励模型准确率：{final_acc:.1f}%")

    # 校准奖励模型：在训练分布序列样本上计算均值和标准差，以便在 PPO 期间归一化奖励。
    # 没有归一化，奖励的绝对尺度是任意的，使优势信号难以解释，KL 惩罚系数也难以调节。
    cal_rewards: list[float] = []
    for name in docs[:200]:
        tok = [unique_chars.index(ch) for ch in name]
        cal_rewards.append(score_completion(tok, VOCAB_SIZE, reward_params))
    reward_mean = sum(cal_rewards) / len(cal_rewards)
    reward_var = sum((r - reward_mean) ** 2 for r in cal_rewards) / len(cal_rewards)
    reward_std = max(math.sqrt(reward_var), 1e-4)

    def normalized_reward(token_ids: list[int]) -> float:
        """返回结合学习到的奖励模型和长度塑形的奖励。

        归一化的奖励模型分数捕获了从成对比较中学习到的字符级偏好。长度塑形项为偏好的
        名字长度（4-7 个字符）提供了显式信号，因为 MLP 奖励模型可能对分布外的长度
        （空序列、单字符序列）存在盲区，这些从未出现在其训练数据中。

        标注：生产级 RLHF 系统也使用奖励塑形（格式惩罚、安全分类器、长度奖励）。
        我们的长度塑形起着相同的作用。
        """
        n = len(token_ids)
        if n < MIN_GEN_LEN:
            return -3.0

        raw = score_completion(token_ids, VOCAB_SIZE, reward_params)
        norm = (raw - reward_mean) / reward_std

        # 长度塑形：偏好范围内给奖励，范围外给轻微惩罚
        if 4 <= n <= 7:
            length_bonus = 1.0
        elif n == 3:
            length_bonus = 0.0
        else:
            length_bonus = -0.5

        return norm + length_bonus

    # === 第三阶段：PPO 训练 ===
    print("\n=== 第三阶段：PPO 训练 ===")

    value_params = init_value_function(d_features)
    value_param_count = d_features + 1
    print(f"价值函数参数：{value_param_count}（普通浮点数）")
    print(f"PPO 裁剪 epsilon：{PPO_CLIP_EPS} | KL 系数：{KL_COEFF}（平方惩罚）")

    # PPO 微调（Fine-tuning）的全新 Adam 状态（不沿用预训练动量，
    # 因为目标已从语言建模变为奖励最大化）
    m_ppo = [0.0] * len(policy_param_list)
    v_ppo = [0.0] * len(policy_param_list)

    # 存储预训练模型状态用于"PPO 前"对比
    pretrained_param_data: dict[str, list[list[float]]] = {}
    for key, matrix in policy_params.items():
        pretrained_param_data[key] = [[v.data for v in row] for row in matrix]

    # 跟踪 PPO 各步骤的指标用于最终总结
    all_rewards: list[float] = []
    all_kl: list[float] = []

    for step in range(PPO_STEPS):
        # --- 步骤 1：从当前策略生成一批补全 ---
        batch_tokens: list[list[int]] = []
        batch_rewards: list[float] = []
        batch_old_logps: list[float] = []
        batch_ref_logps: list[float] = []
        batch_features: list[list[float]] = []

        for _ in range(BATCH_SIZE):
            gen_tokens = generate_completion(
                policy_params, BOS, VOCAB_SIZE, MAX_GEN_LEN, temperature=0.8
            )
            # 确保非空补全（退化的空序列不提供梯度信号）
            if not gen_tokens:
                gen_tokens = [random.randint(0, VOCAB_SIZE - 2)]

            batch_tokens.append(gen_tokens)

            # --- 步骤 2：用归一化奖励模型评分 ---
            reward = normalized_reward(gen_tokens)
            batch_rewards.append(reward)
            features = sequence_to_features(gen_tokens, VOCAB_SIZE)
            batch_features.append(features)

            # --- 步骤 5：存储旧对数概率（参数更新前）---
            old_logp = compute_log_probs_detached(gen_tokens, BOS, policy_params)
            batch_old_logps.append(old_logp)

            # 用于 KL 惩罚的参考对数概率
            ref_logp = compute_ref_log_probs(gen_tokens)
            batch_ref_logps.append(ref_logp)

        # --- 步骤 3：计算价值基线和优势 ---
        batch_advantages: list[float] = []
        for i in range(BATCH_SIZE):
            val = value_forward(batch_features[i], value_params)
            # 优势 = 奖励 - 基线。这使奖励信号居中，从而降低策略梯度的方差：
            # 优于平均的动作获得正优势（被强化），劣于平均的获得负优势（被抑制）。
            # 没有基线，所有奖励 > 0 都会同等地强化所有动作。
            batch_advantages.append(batch_rewards[i] - val)

        # --- 步骤 6：PPO 更新（通过自动微分）---
        # PPO 裁剪代理目标防止灾难性的大幅更新。
        # 数学公式：L_clip = min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
        # 其中 ratio = pi_new(a|s) / pi_old(a|s) = exp(log_pi_new - log_pi_old)
        # A 为优势。
        #
        # 直觉：原始策略梯度使用 ratio * A，当比率较大（策略变化很大）时可能产生
        # 巨大的更新。PPO 将比率裁剪到 [1-eps, 1+eps]，限制了步长。
        # 这就是"近端"约束：保持接近旧策略。
        total_ppo_loss = Value(0.0)
        total_kl = 0.0

        for i in range(BATCH_SIZE):
            # 用自动微分计算当前对数概率（开销大但必要）
            current_logp = compute_log_probs_autograd(batch_tokens[i], BOS, policy_params)

            # 重要性采样比率：策略对该补全改变了多少？
            # ratio = pi_new(a|s) / pi_old(a|s) = exp(log_pi_new - log_pi_old)
            log_ratio = current_logp - batch_old_logps[i]
            ratio = log_ratio.exp()

            # 裁剪代理目标
            adv = batch_advantages[i]
            surr1 = ratio * adv                                                    # 未裁剪
            surr2 = ratio.clip(1.0 - PPO_CLIP_EPS, 1.0 + PPO_CLIP_EPS) * adv    # 已裁剪

            # 取最小值：这是保守的。当优势 > 0（好动作）时，不允许比率超过 1+eps
            #（防止过度强化）。当优势 < 0（坏动作）时，不允许比率低于 1-eps
            #（防止过度惩罚）。无论如何，更新是有界的。
            if surr1.data < surr2.data:
                ppo_obj = surr1
            else:
                ppo_obj = surr2

            # KL 惩罚：阻止策略偏离参考模型太远。没有该项，策略会崩塌到一个退化的分布，
            # 该分布最大化（不完美的）奖励模型 ── "奖励黑客"。KL 项保留了参考模型的
            # 语言建模质量。
            #
            # 我们使用平方对数比率惩罚：0.5 * (log_pi - log_pi_ref)^2
            # 与原始对数比率（对单个样本可以为负）不同，平方形式始终 >= 0，
            # 并在两个方向上惩罚散度。这等价于 Schulman (2020) 的 "KL 惩罚" 变体。
            kl_per_sample = current_logp.data - batch_ref_logps[i]
            total_kl += abs(kl_per_sample)

            # 通过自动微分的平方 KL 惩罚，使梯度流回策略
            log_diff = current_logp - batch_ref_logps[i]
            kl_penalty = KL_COEFF * log_diff * log_diff * 0.5

            # 总损失：取反 PPO 目标（我们最小化损失，PPO 最大化目标）
            # 加上 KL 惩罚项（始终为正，推动策略趋向参考模型）
            sample_loss = -ppo_obj + kl_penalty
            total_ppo_loss = total_ppo_loss + sample_loss

        # 批次平均
        ppo_loss = total_ppo_loss * (1.0 / BATCH_SIZE)
        avg_kl = total_kl / BATCH_SIZE
        avg_reward = sum(batch_rewards) / BATCH_SIZE

        # 反向传播和仅对策略参数的 Adam 更新
        ppo_loss.backward()

        lr_t = PPO_LR * (1 - step / PPO_STEPS)
        for i, p in enumerate(policy_param_list):
            # 梯度裁剪：防止多步计算图中的梯度爆炸
            #（策略前向传播在每个 PPO 步骤中对批次中的样本运行多次）。
            grad = max(-1.0, min(1.0, p.grad))
            m_ppo[i] = BETA1 * m_ppo[i] + (1 - BETA1) * grad
            v_ppo[i] = BETA2 * v_ppo[i] + (1 - BETA2) * grad ** 2
            m_hat = m_ppo[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_ppo[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        # --- 步骤 7：用 MSE 损失更新价值函数 ---
        for i in range(BATCH_SIZE):
            value_update(batch_features[i], batch_rewards[i], value_params, VALUE_LR)

        all_rewards.append(avg_reward)
        all_kl.append(avg_kl)

        if (step + 1) % 20 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{PPO_STEPS} | 奖励：{avg_reward:.2f} | "
                  f"KL 散度：{avg_kl:.2f} | PPO 损失：{ppo_loss.data:.4f}")

    # === 结果 ===
    print("\n=== 结果 ===")

    # 通过临时恢复权重从预训练模型（PPO 前）生成
    current_data_backup: dict[str, list[list[float]]] = {}
    for key, matrix in policy_params.items():
        current_data_backup[key] = [[v.data for v in row] for row in matrix]
        for r, row in enumerate(matrix):
            for c, v in enumerate(row):
                v.data = pretrained_param_data[key][r][c]

    print("从预训练模型（PPO 前）生成：")
    pre_rewards: list[float] = []
    pre_lengths: list[int] = []
    for i in range(10):
        gen = generate_completion(policy_params, BOS, VOCAB_SIZE, MAX_GEN_LEN, temperature=0.5)
        name = ''.join(unique_chars[t] for t in gen if t < len(unique_chars))
        shaped_r = normalized_reward(gen)
        pre_rewards.append(shaped_r)
        pre_lengths.append(len(gen))
        print(f"  {i + 1:>2}. {name:10s} (reward: {shaped_r:+.2f}, len: {len(gen)})")

    # 恢复 PPO 训练后的权重
    for key, matrix in policy_params.items():
        for r, row in enumerate(matrix):
            for c, v in enumerate(row):
                v.data = current_data_backup[key][r][c]

    print("\n从 PPO 对齐模型生成：")
    post_rewards: list[float] = []
    post_lengths: list[int] = []
    for i in range(10):
        gen = generate_completion(policy_params, BOS, VOCAB_SIZE, MAX_GEN_LEN, temperature=0.5)
        name = ''.join(unique_chars[t] for t in gen if t < len(unique_chars))
        shaped_r = normalized_reward(gen)
        post_rewards.append(shaped_r)
        post_lengths.append(len(gen))
        print(f"  {i + 1:>2}. {name:10s} (reward: {shaped_r:+.2f}, len: {len(gen)})")

    avg_pre = sum(pre_rewards) / len(pre_rewards)
    avg_post = sum(post_rewards) / len(post_rewards)
    avg_pre_len = sum(pre_lengths) / len(pre_lengths)
    avg_post_len = sum(post_lengths) / len(post_lengths)
    avg_kl_final = sum(all_kl[-20:]) / len(all_kl[-20:]) if all_kl else 0.0

    print(f"\n平均奖励 ── PPO 前：{avg_pre:+.2f} | PPO 后：{avg_post:+.2f}")
    print(f"平均长度 ── PPO 前：{avg_pre_len:.1f} | PPO 后：{avg_post_len:.1f}")
    print(f"与参考模型的平均 KL 散度：{avg_kl_final:.2f}")

    elapsed = time.time() - start_time
    print(f"总运行时间：{elapsed:.1f}s")
