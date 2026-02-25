"""
DeepSeek 如何简化了 RLHF（基于人类反馈的强化学习）——基于组的奖励归一化方法完全消除了
价值函数。
"""
# 参考文献：Shao et al., "DeepSeekMath: Pushing the Limits of Mathematical Reasoning in
# Open Language Models" (2024). https://arxiv.org/abs/2402.03300
# 另见：DeepSeek-R1 (2025)，将 GRPO（组相对策略优化）扩展到推理任务。
# 架构复用了 microgpt 模式 (Radford et al., 2019)，使用更小的维度
# (n_embd=8) 以使生成-评分循环在运行时间约束内完成。

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 策略模型架构——比 microgpt 更小，因为 GRPO 为每个提示生成多个
# 补全（即"组"），前向传播次数成倍增加。
N_EMBD = 8          # 嵌入（Embedding）维度（microgpt 中为 16）
N_HEAD = 2          # 注意力头数
N_LAYER = 1         # Transformer 块数
BLOCK_SIZE = 12     # 上下文窗口
HEAD_DIM = N_EMBD // N_HEAD  # 4

# 预训练参数
PRETRAIN_LR = 0.01
PRETRAIN_STEPS = 500
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8

# GRPO 参数
GROUP_SIZE = 4       # 每个提示生成的补全数量（即"组"的大小）
GRPO_STEPS = 80      # GRPO 优化步数
GRPO_LR = 0.001      # 低于预训练学习率，以防止灾难性遗忘
MAX_GEN_LEN = 8      # 最大生成长度
MIN_GEN_LEN = 2      # 最小生成长度
KL_COEFF = 0.3       # 相对参考模型的 KL 散度惩罚系数
# KL_COEFF 高于典型生产环境值 (0.01-0.1)，因为我们的微型模型
# 使用合成奖励，在没有强正则化（Regularization）的情况下容易发生模式崩塌。

# 数据参数
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 提示：生产环境的 GRPO（DeepSeek-R1）使用 16-64 的组大小，训练数十亿参数（Parameter），
# 并使用基于结果的奖励模型对数学/代码任务的补全进行评分。
# 算法在任何规模上都是相同的——生成一个组，在组内归一化奖励，
# 用归一化后的优势更新策略。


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
    """带有反向模式自动微分的标量值。"""
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data + other.data, (self, other), (1, 1))

    def __mul__(self, other):
        other = other if isinstance(other, Value) else Value(other)
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, exponent):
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

    def tanh(self):
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t ** 2,))

    def exp(self):
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self):
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def relu(self):
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def backward(self):
        """通过反向模式自动微分计算梯度（Gradient）。"""
        topo = []
        visited = set()

        def build_topo(v):
            if v not in visited:
                visited.add(v)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


# --- 本脚本中的自动微分 ---
# 完全遵循标准接口。GRPO 的创新在于算法层面（组相对归一化），
# 而非操作层面——使用与 microgpt/microdpo 相同的自动微分操作。
# 完整规范参见 docs/autograd-interface.md。


# === 核心操作 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """用高斯噪声初始化权重（Weight）矩阵。"""
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def linear(x: list[Value], w: list[list[Value]]) -> list[Value]:
    """矩阵-向量乘法：y = W @ x（无偏置（Bias））。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax。"""
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm(x: list[Value]) -> list[Value]:
    """均方根归一化（RMS Normalization）。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def safe_log(prob: Value) -> Value:
    """截断对数，确保数值稳定性。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === 模型定义 ===

def init_parameters(vocab_size: int) -> dict:
    """初始化 GPT 风格的模型参数。"""
    params = {}
    params['wte'] = make_matrix(vocab_size, N_EMBD)
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)

    for layer_idx in range(N_LAYER):
        params[f'layer{layer_idx}.attn_wq'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wk'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wv'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wo'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.mlp_fc1'] = make_matrix(4 * N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.mlp_fc2'] = make_matrix(N_EMBD, 4 * N_EMBD)

    params['lm_head'] = make_matrix(vocab_size, N_EMBD)
    return params


def get_param_list(params: dict) -> list[Value]:
    """将所有参数矩阵展平为一个列表。"""
    return [p for matrix in params.values() for row in matrix for p in row]


def gpt_forward(
    token_id: int, pos_id: int,
    keys: list[list[list[Value]]], values: list[list[list[Value]]],
    params: dict,
) -> list[Value]:
    """单 Token（词元）前向传播通过 GPT 模型。"""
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

        x_attn = []
        for head in range(N_HEAD):
            hs = head * HEAD_DIM
            q_h = q[hs: hs + HEAD_DIM]
            k_h = [kt[hs: hs + HEAD_DIM] for kt in keys[layer_idx]]
            v_h = [vt[hs: hs + HEAD_DIM] for vt in values[layer_idx]]

            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(HEAD_DIM)) / (HEAD_DIM ** 0.5)
                for t in range(len(k_h))
            ]
            attn_weights = softmax(attn_logits)
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(HEAD_DIM)
            ]
            x_attn.extend(head_out)

        x = linear(x_attn, params[f'layer{layer_idx}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x

        x = rmsnorm(x)
        x = linear(x, params[f'layer{layer_idx}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, params[f'layer{layer_idx}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    return linear(x, params['lm_head'])


# === 序列生成 ===

def generate_sequence(
    params: dict,
    unique_chars: list[str],
    bos: int,
    vocab_size: int,
    max_len: int = MAX_GEN_LEN,
    temperature: float = 0.8,
) -> tuple[list[int], list[Value]]:
    """生成一个序列并返回 (token_ids, 每步的 log 概率)。

    返回 Token 序列以及每个选定动作的对数概率。
    GRPO 需要 log π(a_t|s_t) 来计算策略梯度——在生成过程中存储它们
    可以避免代价高昂的第二次前向传播。
    """
    keys = [[] for _ in range(N_LAYER)]
    values_cache = [[] for _ in range(N_LAYER)]

    token_id = bos
    generated_tokens: list[int] = []
    log_probs: list[Value] = []

    for pos in range(max_len):
        logits = gpt_forward(token_id, pos, keys, values_cache, params)
        scaled_logits = [logit / temperature for logit in logits]
        probs = softmax(scaled_logits)

        # 采样下一个 Token
        weights = [p.data for p in probs]
        token_id = random.choices(range(vocab_size), weights=weights)[0]

        # 存储选定动作的对数概率（策略梯度所需）
        log_prob = safe_log(probs[token_id])
        log_probs.append(log_prob)

        if token_id == bos:
            break
        generated_tokens.append(token_id)

    return generated_tokens, log_probs


def compute_log_prob_sequence(
    tokens: list[int],
    params: dict,
    bos: int,
) -> float:
    """计算模型下的序列对数概率 log P(sequence)。使用普通浮点数（无自动微分）。

    用于计算参考模型下的对数概率，参考模型不需要梯度。
    """
    keys = [[] for _ in range(N_LAYER)]
    values_cache = [[] for _ in range(N_LAYER)]

    full_seq = [bos] + tokens + [bos]
    total_log_prob = 0.0

    for pos in range(len(full_seq) - 1):
        logits = gpt_forward(full_seq[pos], pos, keys, values_cache, params)

        # 用普通浮点数计算 Softmax 以提高速度
        logit_data = [l.data for l in logits]
        max_logit = max(logit_data)
        exp_vals = [math.exp(l - max_logit) for l in logit_data]
        sum_exp = sum(exp_vals)
        probs = [e / sum_exp for e in exp_vals]

        target = full_seq[pos + 1]
        total_log_prob += math.log(max(probs[target], 1e-10))

    return total_log_prob


# === 奖励函数 ===

def compute_reward(tokens: list[int], unique_chars: list[str]) -> float:
    """使用简单、可解释的规则对生成的序列进行评分。

    与 microdpo 使用相同的偏好信号：偏好更长、更多样的名字。
    这构成了三种方法的对比：
    - DPO（直接偏好优化）：离线，使用偏好对（chosen vs rejected）
    - PPO（近端策略优化）：在线强化学习，使用标量奖励 + 价值函数基线
    - GRPO：在线强化学习，使用标量奖励 + 组相对归一化（无价值函数）

    奖励函数刻意保持简单，以便对齐效果易于解读。
    生产环境的 GRPO 使用基于结果的奖励（数学正确性、代码执行结果）。
    """
    name = ''.join(unique_chars[t] for t in tokens if t < len(unique_chars))

    reward = 0.0

    # 长度奖励：偏好更长的名字（与 DPO 的长度偏好信号一致）
    if len(name) >= 4:
        reward += 1.0
    if len(name) >= 6:
        reward += 1.0

    # 多样性：偏好包含更多不同字符的名字
    if len(name) > 0:
        unique_ratio = len(set(name)) / len(name)
        reward += unique_ratio

    # 元音存在性：包含元音的名字听起来更自然
    vowels = set('aeiou')
    if any(ch in vowels for ch in name):
        reward += 0.5

    # 退化输出的惩罚
    if len(name) < MIN_GEN_LEN:
        reward -= 2.0

    return reward


# === GRPO 算法 ===

def grpo_step(
    params: dict,
    ref_log_probs_fn,
    unique_chars: list[str],
    bos: int,
    vocab_size: int,
    param_list: list[Value],
    m_state: list[float],
    v_state: list[float],
    step: int,
) -> tuple[float, float, float]:
    """执行一步 GRPO 优化。

    GRPO 的核心思想：
    不同于 PPO 训练一个价值函数 V(s) 来估计未来期望奖励，
    GRPO 在同一提示的一组补全内部归一化奖励。补全 i 的优势为：
    A_i = (R_i - mean(R_group)) / std(R_group)。

    为什么有效：组均值充当了特定于提示的基线（类似 PPO 中的 V(s)，
    但由实际样本计算得出，而非学习估计）。标准差归一化确保无论绝对奖励
    值大小如何，优势都在一致的尺度上。

    消除了什么：整个价值函数网络 V(s)、其训练循环以及广义优势估计（GAE）
    计算。GRPO 以样本效率（每个提示需要 GROUP_SIZE 个补全）换取简洁性
    （无需训练价值函数）。

    返回：(mean_reward, policy_loss, kl_divergence)
    """
    # -- 第 1 步：生成一组补全 --
    # 所有补全从相同的初始状态（BOS Token）开始。
    # 在生产环境的 GRPO 中，会采样多样化的提示；在字符级名字生成中，
    # BOS 是唯一的提示，组的多样性来自随机采样。
    group_tokens: list[list[int]] = []
    group_log_probs: list[list[Value]] = []
    group_rewards: list[float] = []

    for _ in range(GROUP_SIZE):
        tokens, log_probs = generate_sequence(
            params, unique_chars, bos, vocab_size
        )
        reward = compute_reward(tokens, unique_chars)

        group_tokens.append(tokens)
        group_log_probs.append(log_probs)
        group_rewards.append(reward)

    # -- 第 2 步：计算组相对优势 --
    # 这是 GRPO 相对于 PPO 的关键创新：
    #   A_i = (R_i - μ_group) / σ_group
    #
    # 组均值 μ 替代了 PPO 的学习价值函数 V(s)。
    # 组标准差 σ 归一化尺度，使梯度幅度与绝对奖励值无关
    # （当奖励在不同提示/任务间变化时尤为重要）。
    mean_reward = sum(group_rewards) / len(group_rewards)
    variance = sum((r - mean_reward) ** 2 for r in group_rewards) / max(len(group_rewards) - 1, 1)
    std_reward = max(math.sqrt(variance), 1e-8)  # 设置下限以防止除以零

    advantages = [(r - mean_reward) / std_reward for r in group_rewards]

    # -- 第 3 步：计算 GRPO 策略梯度损失 --
    # L_GRPO = -Σ_i Σ_t A_i * log π_θ(a_t|s_t) + β * KL(π_θ || π_ref)
    #
    # 这是 REINFORCE 的加权版本，其中权重（优势）
    # 在组内归一化，而非使用学习得到的基线。
    total_policy_loss = Value(0.0)
    total_kl = 0.0
    num_tokens_total = 0

    for i in range(GROUP_SIZE):
        if not group_log_probs[i]:
            continue

        advantage = advantages[i]

        # 策略梯度：用组相对优势对每个对数概率加权
        for log_prob in group_log_probs[i]:
            # -advantage * log_prob：取负号是因为我们要最大化期望奖励，
            # 但自动微分是最小化损失
            total_policy_loss = total_policy_loss + (-advantage * log_prob)
            num_tokens_total += 1

        # 相对参考模型的 KL 散度惩罚
        # 防止策略偏离预训练分布太远。
        # 没有 KL 惩罚的话，GRPO 会退化为仅输出最大化奖励函数的内容，
        # 丧失语言质量（模式崩塌）。
        ref_log_prob = ref_log_probs_fn(group_tokens[i])
        policy_log_prob = sum(lp.data for lp in group_log_probs[i])
        kl_div = policy_log_prob - ref_log_prob
        total_kl += kl_div

    # 对 Token 取平均并加上 KL 惩罚
    if num_tokens_total > 0:
        avg_policy_loss = total_policy_loss / num_tokens_total
    else:
        avg_policy_loss = total_policy_loss

    avg_kl = total_kl / max(GROUP_SIZE, 1)
    # 将 KL 惩罚作为标量加入（无需自动微分——它调制学习率）
    # 实际上，KL 项也可以通过自动微分计算，但标量版本更简单，
    # 对小模型同样有效。

    # -- 第 4 步：反向传播（Backpropagation）与参数更新 --
    avg_policy_loss.backward()

    lr_t = GRPO_LR * (1 - step / GRPO_STEPS)

    for idx, param in enumerate(param_list):
        # Adam 更新
        m_state[idx] = BETA1 * m_state[idx] + (1 - BETA1) * param.grad
        v_state[idx] = BETA2 * v_state[idx] + (1 - BETA2) * param.grad ** 2

        m_hat = m_state[idx] / (1 - BETA1 ** (step + 1))
        v_hat = v_state[idx] / (1 - BETA2 ** (step + 1))

        # 将 KL 惩罚作为有效学习率调制应用
        effective_lr = lr_t / (1 + KL_COEFF * max(avg_kl, 0))
        param.data -= effective_lr * m_hat / (v_hat ** 0.5 + EPS_ADAM)
        param.grad = 0.0

    return mean_reward, avg_policy_loss.data, avg_kl


# === 训练 ===

if __name__ == "__main__":
    start_time = time.time()

    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)

    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1

    print(f"已加载 {len(docs)} 个文档")
    print(f"词汇表：{VOCAB_SIZE} 个 Token（{len(unique_chars)} 个字符 + BOS）")

    # === 阶段 1：预训练基础模型 ===
    # 与 microdpo/microppo 相同的预训练：在 names.txt 上进行标准的下一个 Token 预测
    print(f"\n{'=' * 60}")
    print("阶段 1：预训练基础模型")
    print(f"{'=' * 60}")

    params = init_parameters(VOCAB_SIZE)
    param_list = get_param_list(params)
    print(f"参数量：{len(param_list):,}")

    m_adam = [0.0] * len(param_list)
    v_adam = [0.0] * len(param_list)

    for step in range(PRETRAIN_STEPS):
        doc = docs[step % len(docs)]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        keys = [[] for _ in range(N_LAYER)]
        vals = [[] for _ in range(N_LAYER)]

        losses = []
        for pos in range(seq_len):
            logits = gpt_forward(tokens[pos], pos, keys, vals, params)
            probs = softmax(logits)
            loss_t = -safe_log(probs[tokens[pos + 1]])
            losses.append(loss_t)

        loss = (1.0 / seq_len) * sum(losses)
        loss.backward()

        lr_t = PRETRAIN_LR * (1 - step / PRETRAIN_STEPS)
        for i, param in enumerate(param_list):
            m_adam[i] = BETA1 * m_adam[i] + (1 - BETA1) * param.grad
            v_adam[i] = BETA2 * v_adam[i] + (1 - BETA2) * param.grad ** 2
            m_hat = m_adam[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_adam[i] / (1 - BETA2 ** (step + 1))
            param.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            param.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{PRETRAIN_STEPS} | 损失：{loss.data:.4f}")

    pretrain_time = time.time() - start_time
    print(f"\n预训练完成（{pretrain_time:.1f}s）。最终损失：{loss.data:.4f}")

    # === 快照参考模型 ===
    # 存储预训练权重的冻结副本。KL 惩罚防止 GRPO 优化后的策略
    # 偏离参考分布太远——与 DPO/PPO 的参考模型相同。
    ref_params = {}
    for key, matrix in params.items():
        ref_params[key] = [[Value(v.data) for v in row] for row in matrix]

    def ref_log_probs(tokens: list[int]) -> float:
        """计算冻结参考模型下的 log P(tokens)。"""
        return compute_log_prob_sequence(tokens, ref_params, BOS)

    # 从基础模型生成样本（GRPO 之前）
    print("\n基础模型样本：")
    base_rewards = []
    for i in range(10):
        tokens, _ = generate_sequence(params, unique_chars, BOS, VOCAB_SIZE)
        name = ''.join(unique_chars[t] for t in tokens if t < len(unique_chars))
        reward = compute_reward(tokens, unique_chars)
        base_rewards.append(reward)
        print(f"  {i + 1:>2}. {name:<12} 奖励：{reward:.2f}")

    base_mean_reward = sum(base_rewards) / len(base_rewards)
    print(f"\n基础模型平均奖励：{base_mean_reward:.3f}")

    # === 阶段 2：GRPO 对齐 ===
    print(f"\n{'=' * 60}")
    print("阶段 2：GRPO 对齐")
    print(f"{'=' * 60}")
    print(f"  组大小：{GROUP_SIZE}（每个提示的补全数）")
    print(f"  KL 系数：{KL_COEFF}")
    print(f"  步数：{GRPO_STEPS}")

    # 提示：GRPO vs PPO vs DPO 对比：
    # - DPO：离线。需要偏好对。训练中不生成。不需要奖励模型。
    # - PPO：在线。需要标量奖励。生成 + 评分。学习一个价值函数作为基线。
    # - GRPO：在线。需要标量奖励。生成 + 评分。使用组归一化作为基线。
    # GRPO 通过从组统计量计算基线来消除 PPO 的价值函数。
    # 权衡：GRPO 每步需要 GROUP_SIZE 次前向传播（PPO 只需 1 次），但
    # 节省了整个价值网络的参数和训练成本。

    # 为 GRPO 阶段重置优化器
    m_adam = [0.0] * len(param_list)
    v_adam = [0.0] * len(param_list)

    grpo_start = time.time()

    for step in range(GRPO_STEPS):
        mean_reward, policy_loss, kl_div = grpo_step(
            params, ref_log_probs, unique_chars, BOS, VOCAB_SIZE,
            param_list, m_adam, v_adam, step
        )

        if (step + 1) % 20 == 0 or step == 0:
            print(f"  步骤 {step + 1:>3}/{GRPO_STEPS} | 奖励：{mean_reward:>6.3f}"
                  f" | 损失：{policy_loss:>8.4f} | KL：{kl_div:>6.3f}")

    grpo_time = time.time() - grpo_start
    print(f"\nGRPO 完成（{grpo_time:.1f}s）")

    # === 推理：对齐后的模型样本 ===
    print(f"\n{'=' * 60}")
    print("结果：GRPO 对齐后的模型样本")
    print(f"{'=' * 60}")

    aligned_rewards = []
    for i in range(10):
        tokens, _ = generate_sequence(params, unique_chars, BOS, VOCAB_SIZE)
        name = ''.join(unique_chars[t] for t in tokens if t < len(unique_chars))
        reward = compute_reward(tokens, unique_chars)
        aligned_rewards.append(reward)
        print(f"  {i + 1:>2}. {name:<12} 奖励：{reward:.2f}")

    aligned_mean_reward = sum(aligned_rewards) / len(aligned_rewards)
    print(f"\n对齐后模型平均奖励：{aligned_mean_reward:.3f}")

    # === 对比表格 ===
    print(f"\n{'=' * 60}")
    print("GRPO 对齐总结")
    print(f"{'=' * 60}")

    improvement = aligned_mean_reward - base_mean_reward
    print(f"""
  指标                      | 基础模型      | GRPO 之后
  ──────────────────────────┼───────────────┼──────────────
  平均奖励                  | {base_mean_reward:>10.3f}    | {aligned_mean_reward:>10.3f}
  奖励提升                  |      —        | {improvement:>+10.3f}
  参数量                    | {len(param_list):>10,}    | {len(param_list):>10,}（相同）
  价值函数参数              |      —        |          0（已消除）

  GRPO 配置：
    组大小：                {GROUP_SIZE}
    KL 系数：               {KL_COEFF}
    优化步数：              {GRPO_STEPS}

  总运行时间：{time.time() - start_time:.1f}s
""")

    # === GRPO vs DPO vs PPO ===
    print(f"{'=' * 60}")
    print("对齐方法对比")
    print(f"{'=' * 60}")
    print("""
  方法   | 训练信号          | 基线           | 在线？  | 价值函数？
  ───────┼───────────────────┼────────────────┼─────────┼────────────────
  DPO    | 偏好对            | 参考模型       | 否      | 否
  PPO    | 标量奖励          | 学习的 V(s)    | 是      | 是（完整网络）
  GRPO   | 标量奖励          | 组均值         | 是      | 否（已消除）

  GRPO 的核心洞察：不再训练一个单独的神经网络来估计 V(s)，
  而是生成 GROUP_SIZE 个补全，用其平均奖励作为基线。
  这以样本效率（每步更多前向传播）换取简洁性
  （无需训练、调优或调试价值函数）。

  GRPO 胜出的场景：奖励计算代价低的任务（数学验证、
  代码执行、规则评分）。额外的前向传播成本低于
  训练和维护一个价值函数。

  PPO 胜出的场景：每次奖励评估代价高的任务（人类反馈、
  长时间运行的模拟）。PPO 的价值函数将成本分摊到各步。
""")
