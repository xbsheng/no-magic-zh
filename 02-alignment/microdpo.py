"""
DPO（直接偏好优化）：使用单一对比损失将语言模型与人类偏好对齐——不需要奖励模型，
不需要强化学习，仅通过在偏好对上进行监督学习即可实现。
"""
# 参考文献：Rafailov et al., "Direct Preference Optimization: Your Language Model is
# Secretly a Reward Model" (2023). https://arxiv.org/abs/2305.18290
# 架构复用了 microgpt 模式 (Radford et al., 2019)，并做了教学性简化：
# RMSNorm、ReLU、无偏置（Bias）。

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构——与 microgpt 保持一致，便于直接对比
N_EMBD = 16         # 嵌入（Embedding）维度 (d_model)
N_HEAD = 4          # 注意力头数
N_LAYER = 1         # Transformer 块数
BLOCK_SIZE = 16     # 上下文窗口长度
HEAD_DIM = N_EMBD // N_HEAD  # 每个头 4 维

# 训练（Training）——基座模型预训练
BASE_LR = 0.01
BASE_STEPS = 700

# 训练——DPO（直接偏好优化）对齐
DPO_LR = 0.003
DPO_STEPS = 60
DPO_BETA = 0.1
# Beta 控制对齐强度。低 beta (0.01) 几乎不会让策略偏离参考模型；
# 高 beta (1.0) 会激进地将分布重塑为偏好的补全，但有模式坍缩的风险。
# 0.1 是论文中的标准起点。
# 直觉上：beta 是隐式奖励模型的逆温度——更高的 beta 意味着更尖锐的偏好。

# 共享优化器（Optimizer）常量
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8

# 数据
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 推理（Inference）
TEMPERATURE = 0.5
NUM_SAMPLES = 10

# 提示：总计约 4,200 个参数（Parameter）。生产级 DPO（Llama-2-Chat、Zephyr）对齐的模型
# 拥有数十亿参数，使用数千条人工标注的偏好对。算法完全相同，只是规模不同。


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
    """带有反向模式自动微分的标量值。

    每个前向操作记录其局部导数 (dout/dinput)。backward() 按反向拓扑序
    遍历计算图，通过链式法则累积梯度（Gradient）：
    dLoss/dx = 对所有路径求和（路径上局部梯度的乘积）。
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


# --- 本脚本中的自动微分差异 ---
# 此 Value 类遵循标准接口（参见 docs/autograd-interface.md），
# 没有在基础集合之外做任何扩展。safe_log() 用于对数概率计算中的数值稳定性。


# === 参数初始化 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """初始化权重（Weight）矩阵 ~ N(0, std)。标准差 0.08 是针对此微型模型经验调优的；
    更大的模型使用 Xavier/Glorot 缩放 (std = 1/sqrt(d_in))。"""
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def init_parameters(vocab_size: int) -> dict[str, list[list[Value]]]:
    """初始化所有模型参数：嵌入、注意力、MLP 和语言模型头。"""
    params: dict[str, list[list[Value]]] = {}

    params['wte'] = make_matrix(vocab_size, N_EMBD)
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)

    for layer_idx in range(N_LAYER):
        params[f'layer{layer_idx}.attn_wq'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wk'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wv'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wo'] = make_matrix(N_EMBD, N_EMBD)

        # MLP：先扩展 4 倍再收缩（GPT 前馈（Feedforward）容量的惯例）
        params[f'layer{layer_idx}.mlp_fc1'] = make_matrix(4 * N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.mlp_fc2'] = make_matrix(N_EMBD, 4 * N_EMBD)

    params['lm_head'] = make_matrix(vocab_size, N_EMBD)

    return params


def flatten_params(params: dict[str, list[list[Value]]]) -> list[Value]:
    """将参数字典中的所有 Value 对象收集到一个扁平列表中。"""
    return [p for matrix in params.values() for row in matrix for p in row]


def snapshot_weights(params: dict[str, list[list[Value]]]) -> dict[str, list[list[float]]]:
    """将所有参数值深拷贝为纯浮点数，用作参考模型。

    参考模型是预训练策略的冻结快照。DPO 需要它来计算对数概率比：
    策略偏离起始点了多少？存储纯浮点数（而非 Value 对象）至关重要，原因有二：
    1. 无自动微分开销——参考模型的前向传播在不构建计算图的情况下快约 10 倍
    2. 无梯度污染——参考模型绝不能接收梯度更新
    """
    return {
        key: [[v.data for v in row] for row in matrix]
        for key, matrix in params.items()
    }


# === 核心运算 ===

def linear(x: list[Value], w: list[list[Value]]) -> list[Value]:
    """矩阵-向量乘法：y = W @ x。对于形状为 [n_out, n_in] 的 W 和形状为 [n_in] 的 x，
    输出 y 形状为 [n_out]，其中 y[i] = sum_j W[i,j] * x[j]。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def linear_float(x: list[float], w: list[list[float]]) -> list[float]:
    """使用纯浮点数的矩阵-向量乘法。与 linear() 完全相同，但操作原始浮点数，
    用于参考模型的前向传播——不构建自动微分计算图。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def softmax(logits: list[Value]) -> list[Value]:
    """稳定 Softmax：在 exp 之前减去最大值以防止溢出。
    softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))"""
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def softmax_float(logits: list[float]) -> list[float]:
    """参考模型使用的纯浮点数稳定 Softmax。"""
    max_val = max(logits)
    exp_vals = [math.exp(v - max_val) for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm(x: list[Value]) -> list[Value]:
    """RMS 归一化：x / sqrt(mean(x^2) + eps)。
    比 LayerNorm 更简单（无均值中心化、无可学习仿射变换）。用于 LLaMA、Gemma。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def rmsnorm_float(x: list[float]) -> list[float]:
    """参考模型使用的纯浮点数 RMS 归一化。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def safe_log(prob: Value) -> Value:
    """截断的 log 用于数值稳定性。防止 log(0) = -inf 破坏梯度传播。
    该节点以 prob 作为子节点手动构建，使梯度能通过计算图回传
    （不会因截断而被切断）。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === GPT 前向传播（策略模型——自动微分） ===

def gpt_forward(
    token_id: int,
    pos_id: int,
    keys: list[list[list[Value]]],
    values: list[list[list[Value]]],
    params: dict[str, list[list[Value]]],
) -> list[Value]:
    """策略模型的单 Token（词元）前向传播（带自动微分）。

    返回词汇表上的 logits。Keys/values 累积 KV 缓存，用于因果注意力，
    无需显式掩码。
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
        v_proj = linear(x, params[f'layer{layer_idx}.attn_wv'])

        keys[layer_idx].append(k)
        values[layer_idx].append(v_proj)

        x_attn: list[Value] = []
        for head in range(N_HEAD):
            hs = head * HEAD_DIM
            q_head = q[hs : hs + HEAD_DIM]
            k_head = [k_t[hs : hs + HEAD_DIM] for k_t in keys[layer_idx]]
            v_head = [v_t[hs : hs + HEAD_DIM] for v_t in values[layer_idx]]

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

        x = rmsnorm(x)
        x = linear(x, params[f'layer{layer_idx}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, params[f'layer{layer_idx}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    return linear(x, params['lm_head'])


# === GPT 前向传播（参考模型——纯浮点数） ===

def gpt_forward_float(
    token_id: int,
    pos_id: int,
    keys: list[list[list[float]]],
    values: list[list[list[float]]],
    params: dict[str, list[list[float]]],
) -> list[float]:
    """冻结参考模型的单 Token 纯浮点数前向传播。

    结构上与 gpt_forward() 完全相同，但完全使用浮点数操作。
    不构建计算图，因此快约 10 倍。参考模型永远不会被更新，
    因此不需要梯度。
    """
    tok_emb = params['wte'][token_id]
    pos_emb = params['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm_float(x)

    for layer_idx in range(N_LAYER):
        x_residual = x
        x = rmsnorm_float(x)

        q = linear_float(x, params[f'layer{layer_idx}.attn_wq'])
        k = linear_float(x, params[f'layer{layer_idx}.attn_wk'])
        v_proj = linear_float(x, params[f'layer{layer_idx}.attn_wv'])

        keys[layer_idx].append(k)
        values[layer_idx].append(v_proj)

        x_attn: list[float] = []
        for head in range(N_HEAD):
            hs = head * HEAD_DIM
            q_head = q[hs : hs + HEAD_DIM]
            k_head = [k_t[hs : hs + HEAD_DIM] for k_t in keys[layer_idx]]
            v_head = [v_t[hs : hs + HEAD_DIM] for v_t in values[layer_idx]]

            attn_logits = [
                sum(q_head[j] * k_head[t][j] for j in range(HEAD_DIM)) / (HEAD_DIM ** 0.5)
                for t in range(len(k_head))
            ]
            attn_weights = softmax_float(attn_logits)

            head_output = [
                sum(attn_weights[t] * v_head[t][j] for t in range(len(v_head)))
                for j in range(HEAD_DIM)
            ]
            x_attn.extend(head_output)

        x = linear_float(x_attn, params[f'layer{layer_idx}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x

        x = rmsnorm_float(x)
        x = linear_float(x, params[f'layer{layer_idx}.mlp_fc1'])
        x = [max(0.0, xi) for xi in x]  # 纯浮点数上的 ReLU
        x = linear_float(x, params[f'layer{layer_idx}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    return linear_float(x, params['lm_head'])


# === 序列对数概率 ===

def sequence_log_prob_policy(
    tokens: list[int],
    params: dict[str, list[list[Value]]],
) -> Value:
    """使用自动微分计算策略模型下的 log P(序列)。

    数学：log P(x_0, x_1, ..., x_T) = sum_{t=0}^{T-1} log P(x_{t+1} | x_0..x_t)
    每一项是给定所有前序 Token 后下一个 Token 的对数概率。
    求和通过自动微分计算图传递，使 DPO 梯度能到达每个参数。
    """
    keys = [[] for _ in range(N_LAYER)]
    vals = [[] for _ in range(N_LAYER)]
    total_log_prob = Value(0.0)

    for pos in range(len(tokens) - 1):
        logits = gpt_forward(tokens[pos], pos, keys, vals, params)
        probs = softmax(logits)
        total_log_prob = total_log_prob + safe_log(probs[tokens[pos + 1]])

    return total_log_prob


def sequence_log_prob_reference(
    tokens: list[int],
    ref_params: dict[str, list[list[float]]],
) -> float:
    """使用纯浮点数计算冻结参考模型下的 log P(序列)。

    数学与 sequence_log_prob_policy 相同，但没有自动微分开销。返回纯浮点数，
    因为参考模型永远不会被更新——其对数概率在 DPO 损失中是常量。
    """
    keys: list[list[list[float]]] = [[] for _ in range(N_LAYER)]
    vals: list[list[list[float]]] = [[] for _ in range(N_LAYER)]
    total_log_prob = 0.0

    for pos in range(len(tokens) - 1):
        logits = gpt_forward_float(tokens[pos], pos, keys, vals, ref_params)
        probs = softmax_float(logits)
        prob_next = max(probs[tokens[pos + 1]], 1e-10)
        total_log_prob += math.log(prob_next)

    return total_log_prob


# === DPO 损失（Loss） ===

def dpo_loss(
    chosen_tokens: list[int],
    rejected_tokens: list[int],
    params: dict[str, list[list[Value]]],
    ref_params: dict[str, list[list[float]]],
    beta: float,
) -> tuple[Value, float, float]:
    """计算单个偏好对的 DPO 损失。

    数学：L_DPO = -log(sigma(beta * (log pi(y_w|x)/pi_ref(y_w|x) - log pi(y_l|x)/pi_ref(y_l|x))))

    其中：
        y_w = 被选择的（偏好的）补全
        y_l = 被拒绝的补全
        pi = 策略模型（可训练）
        pi_ref = 参考模型（冻结的预训练快照）
        sigma = sigmoid 函数
        beta = 对齐强度（隐式奖励模型的逆温度）

    对数比 log(pi/pi_ref) 衡量策略相对于参考模型在给定序列上偏离了多少。
    DPO 将此比率在被选择序列上推高，在被拒绝序列上压低。
    Rafailov et al. 的核心洞察：此对比目标等价于使用隐式奖励模型
    r(x, y) = beta * log(pi(y|x) / pi_ref(y|x)) 进行强化学习，
    但无需显式训练该奖励模型。

    返回：(loss, chosen_reward, rejected_reward)，其中 rewards 是
    用于监控对齐进展的隐式奖励值。
    """
    # 策略对数概率（通过自动微分计算图）
    log_pi_chosen = sequence_log_prob_policy(chosen_tokens, params)
    log_pi_rejected = sequence_log_prob_policy(rejected_tokens, params)

    # 参考对数概率（纯浮点数，不需要梯度）
    log_ref_chosen = sequence_log_prob_reference(chosen_tokens, ref_params)
    log_ref_rejected = sequence_log_prob_reference(rejected_tokens, ref_params)

    # 对数比：策略相对于参考偏离了多少？
    # 数学：log(pi(y|x) / pi_ref(y|x)) = log pi(y|x) - log pi_ref(y|x)
    log_ratio_chosen = log_pi_chosen - log_ref_chosen
    log_ratio_rejected = log_pi_rejected - log_ref_rejected

    # 隐式奖励差（sigmoid 的参数）
    # 数学：delta = beta * (log_ratio_chosen - log_ratio_rejected)
    # 正的 delta 意味着策略比参考模型更偏好被选择的序列而非被拒绝的序列。
    delta = beta * (log_ratio_chosen - log_ratio_rejected)

    # 数值稳定的 sigmoid：-log(sigma(x)) = log(1 + exp(-x))
    # 对于大正数 x：log(1 + exp(-x)) ~ exp(-x) ~ 0（损失接近 0，偏好正确）
    # 对于大负数 x：log(1 + exp(-x)) ~ -x（损失增大，偏好错误）
    # 我们通过以下方式实现：loss = -log(sigma(delta)) = log(1 + exp(-delta))
    # 使用 logsigmoid 恒等式避免直接计算 sigma，后者可能溢出。
    neg_delta = -delta
    # 稳定的 log(1 + exp(z))：当 z >> 0 时使用 z 本身，当 z << 0 时使用 exp(z)
    if neg_delta.data > 20.0:
        # 对于非常大的 neg_delta，exp(-delta) 占主导：log(1+exp(z)) ~ z
        loss = neg_delta
    else:
        loss = (Value(1.0) + neg_delta.exp()).log()

    # 用于监控的隐式奖励（纯浮点数，不属于损失计算图的一部分）
    # 数学：r(x, y) = beta * log(pi(y|x) / pi_ref(y|x))
    # DPO 策略隐式分配给每个补全的奖励值。
    chosen_reward = beta * log_ratio_chosen.data
    rejected_reward = beta * log_ratio_rejected.data

    return loss, chosen_reward, rejected_reward


# === 偏好对构建 ===

def create_preference_pairs(
    docs: list[str],
    unique_chars: list[str],
    bos: int,
    min_prompt_len: int = 2,
    max_prompt_len: int = 3,
) -> list[tuple[list[int], list[int]]]:
    """从训练数据中创建合成偏好对。

    策略：偏好更长的名字而非更短的。对于每个名字，取前 2-3 个字符作为
    共享提示前缀，然后将长补全（被选择）与共享相同前缀的短补全（被拒绝）配对。

    为什么用长度作为偏好信号？因为它简单、可验证，且不需要人工标注。
    DPO 训练后，策略应该生成比参考模型更长的名字——这是一个可衡量的
    行为变化，证明算法有效。

    生产级 DPO 使用人工标注的偏好对（例如，"回复 A 比回复 B 更有帮助"）。
    损失函数完全相同，只是偏好信号不同。
    """
    # 按前缀（前 2-3 个字符）对名字进行分组
    from collections import defaultdict
    prefix_groups: dict[str, list[str]] = defaultdict(list)

    for doc in docs:
        if len(doc) < 2:
            continue
        for plen in range(min_prompt_len, min(max_prompt_len + 1, len(doc))):
            prefix = doc[:plen]
            prefix_groups[prefix].append(doc)

    pairs: list[tuple[list[int], list[int]]] = []

    for prefix, names in prefix_groups.items():
        # 分为长（被选择）和短（被拒绝）的补全
        long_names = [n for n in names if len(n) >= 5]
        short_names = [n for n in names if len(n) <= 3]

        if not long_names or not short_names:
            continue

        # 创建配对：每个长名字与共享前缀的短名字配对
        for long_name in long_names[:2]:  # 限制数量以避免每个前缀产生过多对
            short_name = random.choice(short_names)

            # 分词：包含 BOS 标记的完整序列
            chosen_tokens = [bos] + [unique_chars.index(ch) for ch in long_name] + [bos]
            rejected_tokens = [bos] + [unique_chars.index(ch) for ch in short_name] + [bos]

            # 截断到块大小
            chosen_tokens = chosen_tokens[:BLOCK_SIZE + 1]
            rejected_tokens = rejected_tokens[:BLOCK_SIZE + 1]

            pairs.append((chosen_tokens, rejected_tokens))

    random.shuffle(pairs)
    return pairs


# === 生成 ===

def generate_names(
    params: dict[str, list[list[Value]]],
    unique_chars: list[str],
    bos: int,
    vocab_size: int,
    num_samples: int = 10,
    temperature: float = 0.5,
) -> list[str]:
    """通过自回归（Autoregressive）采样从模型生成名字。"""
    results: list[str] = []
    for _ in range(num_samples):
        keys = [[] for _ in range(N_LAYER)]
        vals = [[] for _ in range(N_LAYER)]
        token_id = bos
        generated: list[str] = []
        for pos in range(BLOCK_SIZE):
            logits = gpt_forward(token_id, pos, keys, vals, params)
            scaled = [logit / temperature for logit in logits]
            probs = softmax(scaled)
            token_id = random.choices(
                range(vocab_size), weights=[p.data for p in probs]
            )[0]
            if token_id == bos:
                break
            generated.append(unique_chars[token_id])
        results.append(''.join(generated))
    return results


# === 训练 ===

if __name__ == "__main__":
    start_time = time.time()

    # -- 加载并准备数据 --
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)

    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1

    print(f"已加载 {len(docs)} 个文档")

    # =========================================================================
    # === 第一阶段：预训练基座模型 ===
    # =========================================================================
    # 标准语言模型训练：根据所有前序字符预测下一个字符。
    # 这将生成 DPO 后续用于对齐的基座策略。
    print("\n=== 第一阶段：预训练基座模型 ===")
    params = init_parameters(VOCAB_SIZE)
    param_list = flatten_params(params)
    print(f"参数量：{len(param_list):,}")

    m_state = [0.0] * len(param_list)
    v_state = [0.0] * len(param_list)

    for step in range(BASE_STEPS):
        doc = docs[step % len(docs)]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        keys = [[] for _ in range(N_LAYER)]
        vals = [[] for _ in range(N_LAYER)]

        losses: list[Value] = []
        for pos in range(seq_len):
            logits = gpt_forward(tokens[pos], pos, keys, vals, params)
            probs = softmax(logits)
            losses.append(-safe_log(probs[tokens[pos + 1]]))

        loss = (1.0 / seq_len) * sum(losses)
        loss.backward()

        lr_t = BASE_LR * (1 - step / BASE_STEPS)
        for i, p in enumerate(param_list):
            m_state[i] = BETA1 * m_state[i] + (1 - BETA1) * p.grad
            v_state[i] = BETA2 * v_state[i] + (1 - BETA2) * p.grad ** 2
            m_hat = m_state[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_state[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{BASE_STEPS} | 损失: {loss.data:.4f}")

    print(f"预训练完成。最终损失: {loss.data:.4f}")

    # =========================================================================
    # === 第二阶段：创建偏好对 ===
    # =========================================================================
    # 在创建偏好对之前，将预训练权重快照为冻结参考模型。
    # 参考模型锚定 DPO 损失——它防止策略过度偏离预训练分布（KL 正则化）。
    print("\n=== 第二阶段：创建偏好对 ===")

    ref_params = snapshot_weights(params)

    preference_pairs = create_preference_pairs(docs, unique_chars, BOS)

    # 限制偏好对数量以控制运行时间。生产级 DPO 使用数千到数百万对；
    # 我们使用 150 对，因为每对需要两次完整的序列前向传播（策略 + 参考）。
    max_pairs = 150
    if len(preference_pairs) > max_pairs:
        preference_pairs = preference_pairs[:max_pairs]

    print(f"已创建 {len(preference_pairs)} 个偏好对（偏好更长的补全）")

    # 展示一个示例对以便理解
    if preference_pairs:
        chosen_ex, rejected_ex = preference_pairs[0]
        chosen_str = ''.join(unique_chars[t] for t in chosen_ex[1:-1])  # 去掉 BOS
        rejected_str = ''.join(unique_chars[t] for t in rejected_ex[1:-1])
        print(f'示例：被选择="{chosen_str}" | 被拒绝="{rejected_str}"')

    # =========================================================================
    # === 第三阶段：DPO 训练 ===
    # =========================================================================
    # 核心 DPO 循环。对于每个偏好对（被选择，被拒绝）：
    # 1. 在策略模型下计算 log P(被选择) 和 log P(被拒绝)（带自动微分）
    # 2. 在参考模型下计算 log P(被选择) 和 log P(被拒绝)（纯浮点数）
    # 3. DPO 损失推动策略增大对数比差距：相对于参考模型，更偏好被选择的，
    #    更排斥被拒绝的。
    #
    # 为什么用 DPO 而不是 RLHF（基于人类反馈的强化学习）（PPO（近端策略优化））？
    # 标准 RLHF 需要：(1) 训练一个奖励模型，(2) 以奖励模型作为信号运行 PPO。
    # DPO 通过证明奖励模型下的最优策略与偏好数据之间存在闭合形式的关系，
    # 将两个步骤合并为单一监督损失。结果是更简单的代码、更少的超参数、无需奖励模型。
    print("\n=== 第三阶段：DPO 训练 ===")
    print(f"Beta: {DPO_BETA}")

    # 为 DPO 阶段重置优化器状态（与预训练有不同的学习动态）
    m_state = [0.0] * len(param_list)
    v_state = [0.0] * len(param_list)

    for step in range(DPO_STEPS):
        # 采样一个小批量的偏好对
        # 使用批量可以减少梯度估计的方差
        batch_size = 4
        batch_indices = [random.randint(0, len(preference_pairs) - 1) for _ in range(batch_size)]

        total_loss = Value(0.0)
        total_chosen_reward = 0.0
        total_rejected_reward = 0.0

        for idx in batch_indices:
            chosen_tokens, rejected_tokens = preference_pairs[idx]
            loss_i, cr, rr = dpo_loss(
                chosen_tokens, rejected_tokens, params, ref_params, DPO_BETA
            )
            total_loss = total_loss + loss_i
            total_chosen_reward += cr
            total_rejected_reward += rr

        # 在批量上取平均
        avg_loss = total_loss * (1.0 / batch_size)
        avg_loss.backward()

        lr_t = DPO_LR * (1 - step / DPO_STEPS)
        for i, p in enumerate(param_list):
            m_state[i] = BETA1 * m_state[i] + (1 - BETA1) * p.grad
            v_state[i] = BETA2 * v_state[i] + (1 - BETA2) * p.grad ** 2
            m_hat = m_state[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_state[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        if (step + 1) % 10 == 0 or step == 0:
            mean_cr = total_chosen_reward / batch_size
            mean_rr = total_rejected_reward / batch_size
            print(
                f"  步骤 {step + 1:>3}/{DPO_STEPS} | "
                f"DPO 损失: {avg_loss.data:.4f} | "
                f"平均被选择奖励: {mean_cr:.2f} | "
                f"平均被拒绝奖励: {mean_rr:.2f}"
            )

    print("DPO 训练完成。")

    # =========================================================================
    # === 结果 ===
    # =========================================================================
    # 对比参考模型（预训练）和 DPO 对齐策略的生成结果。
    # 对齐后的模型平均应生成更长的名字——这就是偏好信号。
    print("\n=== 结果 ===")

    # 通过将参考权重临时加载到新的 Value 对象中来从参考模型生成
    # （生成函数需要 Value 对象）。
    ref_value_params: dict[str, list[list[Value]]] = {
        key: [[Value(v) for v in row] for row in matrix]
        for key, matrix in ref_params.items()
    }

    print("从参考模型生成：")
    ref_names = generate_names(ref_value_params, unique_chars, BOS, VOCAB_SIZE, NUM_SAMPLES, TEMPERATURE)
    for i, name in enumerate(ref_names):
        print(f"  {i + 1:>2}. {name}（长度 {len(name)}）")

    print("\n从 DPO 对齐模型生成：")
    dpo_names = generate_names(params, unique_chars, BOS, VOCAB_SIZE, NUM_SAMPLES, TEMPERATURE)
    for i, name in enumerate(dpo_names):
        print(f"  {i + 1:>2}. {name}（长度 {len(name)}）")

    ref_avg = sum(len(n) for n in ref_names) / len(ref_names) if ref_names else 0
    dpo_avg = sum(len(n) for n in dpo_names) / len(dpo_names) if dpo_names else 0
    print(f"\n平均生成长度 -- 参考模型: {ref_avg:.1f} | DPO 对齐模型: {dpo_avg:.1f}")

    elapsed = time.time() - start_time
    print(f"总运行时间: {elapsed:.1f}s")
