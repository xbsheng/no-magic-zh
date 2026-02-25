"""
最简单的策略梯度（Policy Gradient）算法——对数概率加权如何将奖励信号
转化为梯度（Gradient）更新，以及为什么方差缩减至关重要。
"""
# 参考文献：Williams, "Simple Statistical Gradient-Following Algorithms for Connectionist
# Reinforcement Learning" (1992). https://link.springer.com/article/10.1007/BF00992696
# REINFORCE 是所有现代策略梯度方法（PPO（近端策略优化）、GRPO（组相对策略优化）、
# RLHF（基于人类反馈的强化学习））的基础。
# 本脚本在一个合成序列生成任务上从零实现 REINFORCE，然后
# 演示为什么基线减法对于实际使用至关重要。

from __future__ import annotations

import math
import random
import time

random.seed(42)


# === 常量与超参数 ===

# 词表：小写字母。足够简单以快速训练（Training），又足够丰富以观察
# 策略学习非平凡的结构（元音位置、字符重复）。
VOCAB = list("abcdefghijklmnopqrstuvwxyz")
VOCAB_SIZE = len(VOCAB)

# 策略网络架构
HIDDEN_DIM = 32      # 单隐藏层宽度
CONTEXT_DIM = VOCAB_SIZE + 1  # 输入：当前字符的 one-hot 编码 + 归一化位置

# 序列生成
MAX_SEQ_LEN = 8      # 每个生成序列的最大字符数
MIN_SEQ_LEN = 2      # 应用奖励前的最小长度（避免退化的空输出）

# 训练参数——原始 REINFORCE
RAW_EPISODES = 300       # 原始 REINFORCE 的训练轮数
RAW_LR = 0.01            # 学习率（Learning Rate）
BATCH_SIZE = 8            # 每次梯度更新的序列数

# 训练参数——带基线的 REINFORCE
BASELINE_EPISODES = 300   # 带基线版本的训练轮数
BASELINE_LR = 0.01

# Adam 优化器（Optimizer）
BETA1 = 0.9
BETA2 = 0.999
EPS_ADAM = 1e-8

# 方差追踪：每 N 轮采样梯度范数以比较不同方法
VARIANCE_SAMPLE_INTERVAL = 10


# === 标量自动微分引擎 ===

class Value:
    """带反向模式自动微分的标量值。

    每个前向操作记录其局部导数（dout/dinput）。backward() 按照
    计算图的逆拓扑序回放，通过链式法则累积梯度：
    dLoss/dx = 所有路径上局部梯度乘积的总和。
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
        """通过计算图的拓扑排序进行反向模式自动微分。"""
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


# --- 本脚本中的自动微分 ---
# 该 Value 类遵循标准接口（参见 docs/autograd-interface.md）。
# 无需扩展：REINFORCE 仅需要 log、exp、tanh 和基本算术运算。


# === 奖励函数 ===
# 对生成序列的确定性、可解释规则。策略必须通过试错来发现
# 这些规则——它从不直接看到奖励函数，
# 只能在生成完整序列后获得标量奖励信号。
#
# 路标：这是一个"赌博机"设定，奖励取决于完整序列，
# 而非单个动作。信用分配（哪个字符导致了奖励？）
# 是 REINFORCE 通过对数概率加权来解决的核心挑战。

VOWELS = set("aeiou")

def compute_reward(sequence: list[int]) -> float:
    """用可解释的确定性规则对生成的字符序列评分。

    规则（累加）：
      +1.0  如果序列以元音开头
      +1.0  如果序列以辅音结尾
      +0.5  每出现一个不同的元音（全部5个元音最多 +2.5）
      -1.0  如果任何字符连续重复3次以上
      +1.0  如果长度在4-6个字符（"最佳区间"）
      -2.0  如果长度 < MIN_SEQ_LEN

    这些规则奖励类名称的序列：元音开头、辅音结尾、适中
    长度、多样化字符。最大可达奖励约为 5.5。
    """
    if len(sequence) < MIN_SEQ_LEN:
        return -2.0

    chars = [VOCAB[idx] for idx in sequence]
    reward = 0.0

    # 规则1：以元音开头
    if chars[0] in VOWELS:
        reward += 1.0

    # 规则2：以辅音结尾
    if chars[-1] not in VOWELS:
        reward += 1.0

    # 规则3：奖励元音多样性（鼓励多样、可发音的序列）
    distinct_vowels = len(set(ch for ch in chars if ch in VOWELS))
    reward += 0.5 * distinct_vowels

    # 规则4：惩罚重复（三个连续相同字符）
    for i in range(len(chars) - 2):
        if chars[i] == chars[i + 1] == chars[i + 2]:
            reward -= 1.0
            break  # 一次惩罚就足以提供信号

    # 规则5：最佳长度区间的奖励
    if 4 <= len(sequence) <= 6:
        reward += 1.0

    return reward


# === 策略网络 ===
# 一个简单的 MLP，接收上下文向量（当前字符 + 位置）并输出
# 下一个字符的概率分布。在 actor-critic 术语中这是"actor"，
# 尽管 REINFORCE 使用蒙特卡洛回报而非学习到的 critic。
#
# 架构：context -> linear -> tanh -> linear -> softmax -> sample
# 两层就足够了，因为奖励规则很简单。关键洞察是网络必须输出
# *概率*（通过 Softmax），而非直接输出动作——REINFORCE
# 通过对数概率梯度来调整这些概率。

def init_policy(input_dim: int, hidden_dim: int, output_dim: int) -> dict[str, list[list[Value]]]:
    """用小随机值初始化策略网络权重（Weight）。"""
    params: dict[str, list[list[Value]]] = {}
    # 类 Xavier 缩放：std = 1/sqrt(fan_in) 防止激活值爆炸/消失
    std1 = 1.0 / math.sqrt(input_dim)
    std2 = 1.0 / math.sqrt(hidden_dim)
    params['w1'] = [[Value(random.gauss(0, std1)) for _ in range(input_dim)] for _ in range(hidden_dim)]
    params['b1'] = [[Value(0.0)] for _ in range(hidden_dim)]
    params['w2'] = [[Value(random.gauss(0, std2)) for _ in range(hidden_dim)] for _ in range(output_dim)]
    params['b2'] = [[Value(0.0)] for _ in range(output_dim)]
    return params


def flatten_params(params: dict[str, list[list[Value]]]) -> list[Value]:
    """将参数字典中的所有 Value 对象收集到一个扁平列表中。"""
    return [p for matrix in params.values() for row in matrix for p in row]


def make_context(char_idx: int, position: int) -> list[Value]:
    """构建策略网络的输入向量。

    将当前字符编码为 one-hot 向量并附加归一化位置。
    位置信号让策略学习与位置相关的行为（例如，在开头倾向
    元音，在结尾倾向辅音）。
    """
    context = [Value(0.0)] * CONTEXT_DIM
    if 0 <= char_idx < VOCAB_SIZE:
        context[char_idx] = Value(1.0)
    # 归一化位置：序列开头为 0.0，最大序列末尾为 1.0
    context[VOCAB_SIZE] = Value(position / MAX_SEQ_LEN)
    return context


def policy_forward(context: list[Value], params: dict[str, list[list[Value]]]) -> list[Value]:
    """前向传播：context -> hidden (tanh) -> logits -> Softmax 概率。

    返回 VOCAB_SIZE 个动作（字符）上的概率分布。Softmax 确保
    概率之和为 1 且可微，这对于 REINFORCE 中的对数概率梯度至关重要。
    """
    # 隐藏层：h = tanh(W1 @ x + b1)
    hidden: list[Value] = []
    for i in range(len(params['w1'])):
        h = sum(params['w1'][i][j] * context[j] for j in range(len(context))) + params['b1'][i][0]
        hidden.append(h.tanh())

    # 输出层：logits = W2 @ h + b2
    logits: list[Value] = []
    for i in range(len(params['w2'])):
        logit = sum(params['w2'][i][j] * hidden[j] for j in range(len(hidden))) + params['b2'][i][0]
        logits.append(logit)

    # 数值稳定的 Softmax：在 exp 前减去最大值以防止溢出
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    probs = [e / total for e in exp_vals]

    return probs


def safe_log(prob: Value) -> Value:
    """用于数值稳定性的截断 log。防止 log(0) = -inf。

    手动构建节点，以 prob 作为子节点使梯度能在计算图中流动。
    如果没有这个处理，训练早期的一个零概率就会产生 -inf 损失（Loss）
    和 NaN 梯度，导致整个训练崩溃。
    """
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === 轨迹生成 ===

def generate_trajectory(
    params: dict[str, list[list[Value]]],
    build_graph: bool = True,
) -> tuple[list[int], list[Value], float]:
    """通过从策略中采样生成序列，可选择性地构建自动微分计算图。

    返回：
        actions：每步选择的字符索引列表
        log_probs：每个动作的 log π(a_t | s_t)（如果 build_graph=True 则为 Value 对象）
        reward：完整序列的标量奖励

    策略以自回归（Autoregressive）方式生成字符：每步基于前一个字符和当前位置
    进行条件生成。没有显式建模特殊的"停止"信号；而是生成运行固定长度
    （通过策略隐式的长度分布在检测到低熵时提前停止进行采样，
    或直到 MAX_SEQ_LEN）。

    路标：生产环境的 RL 系统使用显式的停止 token。我们为了简单起见使用
    MAX_SEQ_LEN 的固定长度生成——奖励函数的长度奖励塑造了有效的长度分布。
    """
    actions: list[int] = []
    log_probs: list[Value] = []

    # 以"空"字符上下文开始（位置 0，无前一个字符）
    char_idx = -1  # 开始时无前一个字符

    for pos in range(MAX_SEQ_LEN):
        context = make_context(char_idx, pos)
        probs = policy_forward(context, params)

        # 从概率分布中采样动作
        weights = [p.data for p in probs]
        action = random.choices(range(VOCAB_SIZE), weights=weights)[0]

        # 存储 log π(a_t | s_t)——REINFORCE 所需的核心量
        # 此对数概率将动作与策略参数连接起来：
        # ∇ log π(a|s) 告诉我们如何调整参数以使动作 `a`
        # 在状态 `s` 中变得更可能或更不可能。
        if build_graph:
            log_probs.append(safe_log(probs[action]))
        else:
            log_probs.append(Value(math.log(max(weights[action], 1e-10))))

        actions.append(action)
        char_idx = action

    reward = compute_reward(actions)
    return actions, log_probs, reward


# === REINFORCE 算法 ===
#
# 策略梯度定理（Williams, 1992）：
#   ∇J(θ) = E_τ [ Σ_t R(τ) · ∇ log π_θ(a_t | s_t) ]
#
# 用语言表达：要增加期望奖励，沿着使高奖励动作更可能、
# 低奖励动作更不可能的方向调整参数。调整的幅度与奖励成正比。
#
# 作为自动微分的损失函数（Loss Function）实现：
#   L = -Σ_t R(τ) · log π_θ(a_t | s_t)
#
# 负号是因为我们最小化 L 但想要最大化 J。当我们调用
# L.backward() 时，梯度 ∂L/∂θ = -R · ∂log π/∂θ，所以对 L 的梯度下降
# 等价于对 J 的梯度上升。
#
# 关键洞察：R(τ) 是一个标量，对整条轨迹的对数概率进行加权。
# 好的轨迹（高 R）被强烈强化；差的轨迹被弱强化
# 或被抑制（如果 R < 0）。这就是通过对数概率加权实现的信用分配。

def compute_reinforce_loss(log_probs: list[Value], reward: float) -> Value:
    """REINFORCE 损失：L = -R · Σ_t log π(a_t | s_t)。

    奖励 R 对所有对数概率进行等权加权，因为在我们的设定中，R 取决于
    整个序列而非单个字符。如果有逐步奖励，我们将使用
    折扣未来回报代替完整轨迹奖励。

    数学：∇_θ L = -R · Σ_t ∇_θ log π_θ(a_t | s_t)
    这就是策略梯度——自动微分为我们计算。
    """
    total_log_prob = sum(log_probs)
    return -(reward * total_log_prob)


def compute_reinforce_loss_with_baseline(
    log_probs: list[Value],
    reward: float,
    baseline: float,
) -> Value:
    """带基线的 REINFORCE：L = -(R - b) · Σ_t log π(a_t | s_t)。

    从奖励中减去基线 b 不会改变期望梯度：
      E[R · ∇log π] = E[(R-b) · ∇log π] + b · E[∇log π]
    且 E[∇log π] = 0（得分函数恒等式）。

    但它确实减少了方差。直觉：没有基线时，即使是 R=3 这样的"好"奖励
    也会强化轨迹中的所有动作。有了基线 b=2.5，只有
    超出部分（R-b=0.5）才重要——这是一个更小、信息量更大的信号。基线
    起到了"这条轨迹比平均水平好多少？"的衡量作用。

    最优基线最小化 Var[R · ∇log π]，但即使是简单的奖励滑动平均
    （我们使用的方法）也能显著减少方差。
    """
    advantage = reward - baseline
    total_log_prob = sum(log_probs)
    return -(advantage * total_log_prob)


# === Adam 优化器 ===

def adam_update(
    param_list: list[Value],
    m: list[float],
    v: list[float],
    step: int,
    lr: float,
) -> None:
    """Adam 优化器的一步更新，带梯度裁剪。

    Adam 根据梯度历史为每个参数自适应调整学习率。第一矩（m）提供动量；
    第二矩（v）提供逐参数缩放。
    偏置校正补偿 m 和 v 的零初始化。
    """
    for i, p in enumerate(param_list):
        # 裁剪梯度以防止高方差 REINFORCE 更新导致的梯度爆炸
        grad = max(-1.0, min(1.0, p.grad))
        m[i] = BETA1 * m[i] + (1 - BETA1) * grad
        v[i] = BETA2 * v[i] + (1 - BETA2) * grad ** 2
        m_hat = m[i] / (1 - BETA1 ** (step + 1))
        v_hat = v[i] / (1 - BETA2 ** (step + 1))
        p.data -= lr * m_hat / (v_hat ** 0.5 + EPS_ADAM)
        p.grad = 0.0


# === 训练 ===

if __name__ == "__main__":
    start_time = time.time()

    print("=== REINFORCE：从零实现策略梯度 ===\n")
    print(f"词表：{VOCAB_SIZE} 个字符 (a-z)")
    print(f"序列长度：最多 {MAX_SEQ_LEN} 个字符")
    print(f"奖励规则：元音开头 (+1)、辅音结尾 (+1)、元音多样性 (每个 +0.5)、")
    print(f"  无三连重复 (-1)、长度 4-6 奖励 (+1)、最大可达 ~5.5\n")

    # === 阶段1：原始 REINFORCE（高方差）===
    print("=== 阶段1：原始 REINFORCE（无基线）===")

    policy_raw = init_policy(CONTEXT_DIM, HIDDEN_DIM, VOCAB_SIZE)
    param_list_raw = flatten_params(policy_raw)
    print(f"策略参数：{len(param_list_raw)}")

    m_raw = [0.0] * len(param_list_raw)
    v_raw = [0.0] * len(param_list_raw)

    raw_rewards: list[float] = []
    raw_grad_norms: list[float] = []

    for episode in range(RAW_EPISODES):
        # 生成一批轨迹并累积梯度
        batch_loss = Value(0.0)
        batch_reward = 0.0

        for _ in range(BATCH_SIZE):
            actions, log_probs, reward = generate_trajectory(policy_raw, build_graph=True)
            loss = compute_reinforce_loss(log_probs, reward)
            batch_loss = batch_loss + loss
            batch_reward += reward

        # 对批次取平均（将方差减少 BATCH_SIZE 倍）
        batch_loss = batch_loss * (1.0 / BATCH_SIZE)
        avg_reward = batch_reward / BATCH_SIZE
        raw_rewards.append(avg_reward)

        batch_loss.backward()

        # 追踪梯度范数以比较方差
        if (episode + 1) % VARIANCE_SAMPLE_INTERVAL == 0:
            grad_norm = math.sqrt(sum(p.grad ** 2 for p in param_list_raw))
            raw_grad_norms.append(grad_norm)

        adam_update(param_list_raw, m_raw, v_raw, episode, RAW_LR)

        if (episode + 1) % 50 == 0 or episode == 0:
            recent_avg = sum(raw_rewards[-50:]) / len(raw_rewards[-50:])
            print(f"  轮次 {episode + 1:>4}/{RAW_EPISODES} | "
                  f"批次奖励: {avg_reward:.2f} | 近期平均: {recent_avg:.2f}")

    # === 阶段2：带基线的 REINFORCE（方差缩减）===
    print("\n=== 阶段2：带基线的 REINFORCE ===")

    # 使用相同的初始化种子创建新策略，以进行公平比较
    random.seed(42)
    policy_bl = init_policy(CONTEXT_DIM, HIDDEN_DIM, VOCAB_SIZE)
    param_list_bl = flatten_params(policy_bl)

    m_bl = [0.0] * len(param_list_bl)
    v_bl = [0.0] * len(param_list_bl)

    bl_rewards: list[float] = []
    bl_grad_norms: list[float] = []
    baseline_value = 0.0  # 奖励的滑动平均（指数移动平均）
    baseline_alpha = 0.1  # EMA 衰减率——越高 = 适应越快，噪声越大

    for episode in range(BASELINE_EPISODES):
        batch_loss = Value(0.0)
        batch_reward = 0.0

        for _ in range(BATCH_SIZE):
            actions, log_probs, reward = generate_trajectory(policy_bl, build_graph=True)
            # 与原始 REINFORCE 的唯一区别：减去基线
            loss = compute_reinforce_loss_with_baseline(log_probs, reward, baseline_value)
            batch_loss = batch_loss + loss
            batch_reward += reward

        batch_loss = batch_loss * (1.0 / BATCH_SIZE)
        avg_reward = batch_reward / BATCH_SIZE
        bl_rewards.append(avg_reward)

        # 更新基线：观测奖励的指数移动平均。
        # 这追踪当前策略下的"期望奖励"。随着策略改进，
        # 基线上升，因此只有*优于当前平均水平*的轨迹
        # 才会产生正的优势信号。
        baseline_value = baseline_alpha * avg_reward + (1 - baseline_alpha) * baseline_value

        batch_loss.backward()

        # 追踪梯度范数以比较方差
        if (episode + 1) % VARIANCE_SAMPLE_INTERVAL == 0:
            grad_norm = math.sqrt(sum(p.grad ** 2 for p in param_list_bl))
            bl_grad_norms.append(grad_norm)

        adam_update(param_list_bl, m_bl, v_bl, episode, BASELINE_LR)

        if (episode + 1) % 50 == 0 or episode == 0:
            recent_avg = sum(bl_rewards[-50:]) / len(bl_rewards[-50:])
            print(f"  轮次 {episode + 1:>4}/{BASELINE_EPISODES} | "
                  f"批次奖励: {avg_reward:.2f} | 近期平均: {recent_avg:.2f} | "
                  f"基线: {baseline_value:.2f}")

    # === 方差比较 ===
    print("\n=== 方差比较 ===")

    # 比较两种方法之间的梯度范数统计。
    # 更低的方差 = 更稳定的训练 = 更快的收敛（Convergence）。
    # 基线版本应该产生明显更小的梯度范数，因为
    # 优势值（R - b）以零为中心，不同于原始奖励 R
    # 在策略表现不错时总是正的。

    if raw_grad_norms and bl_grad_norms:
        raw_mean = sum(raw_grad_norms) / len(raw_grad_norms)
        raw_var = sum((g - raw_mean) ** 2 for g in raw_grad_norms) / len(raw_grad_norms)

        bl_mean = sum(bl_grad_norms) / len(bl_grad_norms)
        bl_var = sum((g - bl_mean) ** 2 for g in bl_grad_norms) / len(bl_grad_norms)

        print(f"梯度范数统计（每 {VARIANCE_SAMPLE_INTERVAL} 轮采样）：")
        print(f"  原始 REINFORCE  -- 均值: {raw_mean:.4f}，方差: {raw_var:.4f}")
        print(f"  带基线版本     -- 均值: {bl_mean:.4f}，方差: {bl_var:.4f}")

        if raw_var > 0:
            reduction = (1 - bl_var / raw_var) * 100
            print(f"  方差缩减：{reduction:.1f}%")
        # 路标：理论上，最优基线（最小化梯度估计器的方差）
        # 是 b* = E[R · ||∇log π||²] / E[||∇log π||²]。我们简单的滑动平均
        # 是次优的，但捕获了大部分收益且简单得多。

    # === 奖励比较 ===
    print("\n=== 奖励比较 ===")

    # 比较学习曲线：最后 50 轮的平均奖励
    raw_final = sum(raw_rewards[-50:]) / len(raw_rewards[-50:])
    bl_final = sum(bl_rewards[-50:]) / len(bl_rewards[-50:])
    print(f"平均奖励（最后 50 轮）：")
    print(f"  原始 REINFORCE：{raw_final:.2f}")
    print(f"  带基线版本：    {bl_final:.2f}")

    # === 推理：生成样本 ===
    print("\n=== 生成样本 ===")

    print("\n原始 REINFORCE 策略生成：")
    for i in range(10):
        actions, _, reward = generate_trajectory(policy_raw, build_graph=False)
        name = ''.join(VOCAB[a] for a in actions)
        print(f"  {i + 1:>2}. {name:10s} (奖励: {reward:+.1f})")

    print("\n带基线 REINFORCE 策略生成：")
    for i in range(10):
        actions, _, reward = generate_trajectory(policy_bl, build_graph=False)
        name = ''.join(VOCAB[a] for a in actions)
        print(f"  {i + 1:>2}. {name:10s} (奖励: {reward:+.1f})")

    # === 通往 PPO 的桥梁 ===
    print("\n=== 通往 PPO 的桥梁 ===")
    print("""
REINFORCE 优雅但有两个实际限制，PPO 对此进行了改进：

1. 高方差：即使有基线，梯度估计仍然有噪声，因为
   它使用蒙特卡洛回报（单轨迹奖励）。PPO 使用学习到的
   价值函数（critic）进行更准确的优势估计，加上 GAE
   （广义优势估计）来权衡偏差和方差。

2. 无界更新：REINFORCE 没有约束单次更新能将策略移动多远。
   一条幸运的高奖励轨迹可能导致灾难性的大参数变化，使策略崩溃。
   PPO 添加了"近端"约束：
     L_clip = min(ratio * A, clip(ratio, 1-eps, 1+eps) * A)
   其中 ratio = pi_new(a|s) / pi_old(a|s)。这限制了每步的策略变化幅度。

REINFORCE: ∇J = E[R · ∇log π]           （本脚本实现的内容）
PPO:       ∇J = E[A · ∇log π], clipped   （完整算法见 microppo.py）

REINFORCE 中的基线是 actor-critic 方法中"critic"的雏形。
PPO 用一个预测期望回报的神经网络替代了我们简单的滑动平均，
以潜在偏差为代价换取了更低的方差。
""".rstrip())

    elapsed = time.time() - start_time
    print(f"\n总运行时间：{elapsed:.1f}s")
