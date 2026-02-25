"""
LoRA（低秩适配）：通过向冻结的语言模型中注入微小的可训练矩阵进行微调（Fine-tuning）——
证明权重（Weight）更新存在于低维子空间中。
"""
# 参考文献：Hu et al., "LoRA: Low-Rank Adaptation of Large Language Models" (2021).
# https://arxiv.org/abs/2106.09685
# 架构复用了 microgpt 的模式（Radford et al., 2019），并做了教学性简化：
# RMSNorm、ReLU、无偏置（Bias）。LoRA（低秩适配）适配器应用于 Q 和 V 投影。

from __future__ import annotations

import math
import os
import random
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构——与 microgpt 相同，便于直接对比
N_EMBD = 16         # 嵌入（Embedding）维度（d_model）
N_HEAD = 4          # 注意力（Attention）头数
N_LAYER = 1         # Transformer 块数
BLOCK_SIZE = 16     # 上下文窗口长度
HEAD_DIM = N_EMBD // N_HEAD  # 每个头 4 个维度

# LoRA（低秩适配）超参数
LORA_RANK = 2       # 适配矩阵的秩（r << d_model）
# 秩为 2 意味着每对适配器对权重（Weight）矩阵贡献一个秩-2 的扰动。
# 生产环境的 LoRA 通常使用 r=4..64。在 d_model=16 的情况下，即使 r=2 也能捕捉
# 有意义的结构，同时保持参数（Parameter）量可见地较小，便于演示。

# 训练（Training）——基础模型
BASE_LR = 0.01
BASE_STEPS = 800
# 训练（Training）——LoRA（低秩适配）适配
LORA_LR = 0.01
LORA_STEPS = 500

# 共享优化器（Optimizer）常量
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8

# 数据
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 提示：约 4,200 个基础参数。生产模型有数十亿个。LoRA 的价值在规模上变得
# 非常显著：用 r=16 适配一个 7B 模型意味着只训练约 0.1% 的参数。
# 在我们的玩具规模下比例没那么极端，但机制是完全一样的。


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

    每个前向操作记录其局部导数（dout/dinput）。backward() 按反向拓扑顺序
    回放计算图，通过链式法则累积梯度（Gradient）：
    dLoss/dx = 所有路径上（路径上局部梯度之积）的总和。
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
# 此 Value 类严格遵循标准接口。
# 完整规范请参见 docs/autograd-interface.md。


# === 参数初始化 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """初始化权重矩阵 ~ N(0, std)。标准差 0.08 是针对此微型模型经验调优的；
    更大的模型使用 Xavier/Glorot 缩放（std = 1/sqrt(d_in)）。"""
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def make_lora_A(nrows: int, ncols: int) -> list[list[Value]]:
    """初始化 LoRA A 矩阵 ~ N(0, 0.02)。
    小的随机初始化确保两个适配器（A 和 B）打破对称性。由于 B 从零开始，
    初始的 LoRA 贡献是 A @ 0 = 0，与 A 的值无关——但一旦 B 开始学习，
    A 的随机方向就会提供多样的梯度信号。"""
    return [[Value(random.gauss(0, 0.02)) for _ in range(ncols)] for _ in range(nrows)]


def make_lora_B(nrows: int, ncols: int) -> list[list[Value]]:
    """初始化 LoRA B 矩阵为零。
    # 数学公式：W_adapted = W_frozen + A @ B
    # 初始时：A @ B = A @ 0 = 0，因此适配后的模型与基础模型完全相同。
    # 这很关键：意味着 LoRA 从预训练的解出发，做出微小扰动，
    # 而不是从一个随机偏移出发——那会立即破坏基础模型已学到的内容。"""
    return [[Value(0.0) for _ in range(ncols)] for _ in range(nrows)]


def init_parameters(vocab_size: int) -> dict[str, list[list[Value]]]:
    """初始化所有基础模型参数：嵌入、注意力、MLP 和语言模型头。"""
    params: dict[str, list[list[Value]]] = {}

    params['wte'] = make_matrix(vocab_size, N_EMBD)
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)

    for layer_idx in range(N_LAYER):
        params[f'layer{layer_idx}.attn_wq'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wk'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wv'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wo'] = make_matrix(N_EMBD, N_EMBD)

        # MLP：先扩展 4 倍再收缩（GPT 的前馈（Feedforward）容量惯例）
        params[f'layer{layer_idx}.mlp_fc1'] = make_matrix(4 * N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.mlp_fc2'] = make_matrix(N_EMBD, 4 * N_EMBD)

    params['lm_head'] = make_matrix(vocab_size, N_EMBD)

    return params


def init_lora_adapters() -> dict[str, list[list[Value]]]:
    """为 Q 和 V 注意力投影创建 LoRA 适配器矩阵。

    为什么选择 Q 和 V，而不是 K 或 O？原始 LoRA 论文（Hu et al., 2021）发现，
    适配 Q 和 V 投影能以最少的参数捕获最多与任务相关的信息。
    直觉上：Q 控制"寻找什么"，V 控制"提取什么"——两者都高度依赖于任务。
    K（"宣传什么"）和 O（"如何组合"）在不同任务间变化较小。
    生产环境的 LoRA 通常会适配全部四个投影以获得最高质量。
    """
    adapters: dict[str, list[list[Value]]] = {}

    for layer_idx in range(N_LAYER):
        # Q 适配器：A 的形状为 (N_EMBD, LORA_RANK)，B 的形状为 (LORA_RANK, N_EMBD)
        # 数学公式：Q_adapted = W_q @ x + A_q @ (B_q @ x)
        #   其中 A_q @ B_q 是对 W_q 的秩-r 扰动
        adapters[f'layer{layer_idx}.lora_q_A'] = make_lora_A(N_EMBD, LORA_RANK)
        adapters[f'layer{layer_idx}.lora_q_B'] = make_lora_B(LORA_RANK, N_EMBD)

        # V 适配器：相同结构
        adapters[f'layer{layer_idx}.lora_v_A'] = make_lora_A(N_EMBD, LORA_RANK)
        adapters[f'layer{layer_idx}.lora_v_B'] = make_lora_B(LORA_RANK, N_EMBD)

    return adapters


# === 核心运算 ===

def linear(x: list[Value], w: list[list[Value]]) -> list[Value]:
    """矩阵-向量乘法：y = W @ x。对于形状为 [n_out, n_in] 的 W 和形状为
    [n_in] 的 x，输出 y 的形状为 [n_out]，其中 y[i] = sum_j W[i,j] * x[j]。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def lora_linear(
    x: list[Value],
    w_frozen: list[list[Value]],
    lora_A: list[list[Value]],
    lora_B: list[list[Value]],
) -> list[Value]:
    """LoRA 增强的线性运算：y = W_frozen @ x + A @ (B @ x)。

    数学公式：W_adapted = W_frozen + A @ B（但我们从不显式地构造这个矩阵）
    而是计算：base_out = W_frozen @ x     （形状：d_out）
              lora_mid = B @ x             （形状：r）     -- 投影到低秩空间
              lora_out = A @ lora_mid      （形状：d_out） -- 投影回高维
              result   = base_out + lora_out

    低秩瓶颈（r=2）意味着适配只能在 2 维子空间内修改输出。
    这不是局限——这正是洞见所在：微调的权重更新在经验上是低秩的，
    因此秩-2 的扰动就能捕获大部分有用的适配信号。

    提示：生产环境的 LoRA 还会对适配器输出应用缩放因子 alpha/r。
    我们省略了这一点，因为在 r=2 时该效果会被学习率（Learning Rate）吸收。
    """
    base_out = linear(x, w_frozen)
    # B 将 d_in 投影到 r（压缩步骤）
    lora_hidden = linear(x, lora_B)
    # A 将 r 投影回 d_out（扩展步骤）
    lora_out = linear(lora_hidden, lora_A)
    return [b + l for b, l in zip(base_out, lora_out)]


def softmax(logits: list[Value]) -> list[Value]:
    """稳定的 Softmax：在 exp 之前减去最大值以防止溢出。
    softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))"""
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm(x: list[Value]) -> list[Value]:
    """RMS 归一化：x / sqrt(mean(x^2) + eps)。
    比层归一化（Layer Normalization）更简单（无均值中心化，无可学习仿射变换）。用于 LLaMA、Gemma。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def safe_log(prob: Value) -> Value:
    """裁剪的对数，用于数值稳定性。防止 log(0) = -inf 破坏
    梯度传播。该节点手动构建，以 prob 作为其子节点，
    确保梯度能通过计算图回流（而不是被裁剪截断）。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === GPT 前向传播 ===

def gpt_forward(
    token_id: int,
    pos_id: int,
    keys: list[list[list[Value]]],
    values: list[list[list[Value]]],
    params: dict[str, list[list[Value]]],
    lora: dict[str, list[list[Value]]] | None = None,
) -> list[Value]:
    """单 Token（词元）前向传播。当提供 lora 时，Q 和 V 投影使用
    LoRA 增强的线性运算；所有其他权重保持冻结。

    关键洞见：无论是否激活 LoRA，前向传播在结构上完全相同。
    唯一的区别是 Q 和 V 的计算走 lora_linear() 而不是 linear()。
    这种可组合性正是 LoRA 如此实用的原因——它不需要对模型架构做任何改动，
    只修改选定的权重应用方式。
    """
    # 嵌入：Token 标识 + 位置编码
    tok_emb = params['wte'][token_id]
    pos_emb = params['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for layer_idx in range(N_LAYER):
        x_residual = x
        x = rmsnorm(x)

        # 当 LoRA 适配器可用时，Q 和 V 使用 LoRA 适配器；K 和 O 始终使用基础权重。
        if lora is not None:
            q = lora_linear(
                x,
                params[f'layer{layer_idx}.attn_wq'],
                lora[f'layer{layer_idx}.lora_q_A'],
                lora[f'layer{layer_idx}.lora_q_B'],
            )
            v_proj = lora_linear(
                x,
                params[f'layer{layer_idx}.attn_wv'],
                lora[f'layer{layer_idx}.lora_v_A'],
                lora[f'layer{layer_idx}.lora_v_B'],
            )
        else:
            q = linear(x, params[f'layer{layer_idx}.attn_wq'])
            v_proj = linear(x, params[f'layer{layer_idx}.attn_wv'])

        k = linear(x, params[f'layer{layer_idx}.attn_wk'])

        keys[layer_idx].append(k)
        values[layer_idx].append(v_proj)

        # 多头注意力：每个头操作一个 HEAD_DIM 大小的切片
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

        # MLP 块：扩展 4 倍，ReLU，收缩
        x = rmsnorm(x)
        x = linear(x, params[f'layer{layer_idx}.mlp_fc1'])
        x = [xi.relu() for xi in x]
        x = linear(x, params[f'layer{layer_idx}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    return linear(x, params['lm_head'])


# === 优化器 ===

def adam_step(
    param_list: list[Value],
    m_state: list[float],
    v_state: list[float],
    step: int,
    lr: float,
) -> None:
    """一步 Adam 更新，带偏差校正和线性学习率衰减。

    Adam 为每个参数维护动量（m）和方差（v）估计。
    偏差校正补偿了 m 和 v 的零初始化，
    否则会导致早期更新过小。
    """
    lr_t = lr * (1 - step / max(step + 1, 1))
    for i, param in enumerate(param_list):
        m_state[i] = BETA1 * m_state[i] + (1 - BETA1) * param.grad
        v_state[i] = BETA2 * v_state[i] + (1 - BETA2) * param.grad ** 2
        m_hat = m_state[i] / (1 - BETA1 ** (step + 1))
        v_hat = v_state[i] / (1 - BETA2 ** (step + 1))
        param.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
        param.grad = 0.0


def flatten_params(params: dict[str, list[list[Value]]]) -> list[Value]:
    """将参数字典中所有 Value 对象收集到一个扁平列表中。"""
    return [p for matrix in params.values() for row in matrix for p in row]


# === 评估 ===

def evaluate_loss(
    docs: list[str],
    unique_chars: list[str],
    bos: int,
    vocab_size: int,
    params: dict[str, list[list[Value]]],
    lora: dict[str, list[list[Value]]] | None = None,
    num_samples: int = 50,
) -> float:
    """在一组文档样本上计算平均交叉熵损失（Loss）。
    仅使用 .data（不追踪梯度），以提高效率。"""
    total_loss = 0.0
    total_tokens = 0
    for idx in range(min(num_samples, len(docs))):
        doc = docs[idx]
        tokens = [bos] + [unique_chars.index(ch) for ch in doc] + [bos]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)
        keys = [[] for _ in range(N_LAYER)]
        vals = [[] for _ in range(N_LAYER)]
        for pos in range(seq_len):
            logits = gpt_forward(tokens[pos], pos, keys, vals, params, lora)
            probs = softmax(logits)
            prob_target = max(probs[tokens[pos + 1]].data, 1e-10)
            total_loss += -math.log(prob_target)
            total_tokens += 1
    return total_loss / total_tokens if total_tokens > 0 else float('inf')


def generate_names(
    params: dict[str, list[list[Value]]],
    unique_chars: list[str],
    bos: int,
    vocab_size: int,
    lora: dict[str, list[list[Value]]] | None = None,
    num_samples: int = 5,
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
            logits = gpt_forward(token_id, pos, keys, vals, params, lora)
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
    # -- 加载并拆分数据 --
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    print(f"已加载 {len(docs)} 个文档")

    # 按首字母拆分：A-M 用于基础训练，N-Z 用于 LoRA 适配。
    # 这创建了一个干净的分布偏移——两半数据具有不同的字符频率分布
    #（例如，N-Z 的名字更多地使用字母 n, s, t, r）。
    # LoRA 必须在不从头重新训练的情况下，适配模型已学到的字符统计特征。
    base_docs = [d for d in docs if d[0].upper() <= 'M']
    lora_docs = [d for d in docs if d[0].upper() > 'M']
    random.shuffle(base_docs)
    random.shuffle(lora_docs)

    print(f"基础训练集：{len(base_docs)} 个名字（A-M）")
    print(f"LoRA 适配集：{len(lora_docs)} 个名字（N-Z）")

    # 从完整语料构建词汇表（两个拆分共享相同的字符集）
    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1

    # === 阶段 A：基础模型训练 ===
    print("\n=== 阶段 A：基础模型训练 ===")
    params = init_parameters(VOCAB_SIZE)
    base_param_list = flatten_params(params)
    print(f"参数量：{len(base_param_list):,}")

    m_base = [0.0] * len(base_param_list)
    v_base = [0.0] * len(base_param_list)

    for step in range(BASE_STEPS):
        doc = base_docs[step % len(base_docs)]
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

        # 线性学习率衰减防止在损失曲面在最优点附近变陡时过冲
        lr_t = BASE_LR * (1 - step / BASE_STEPS)
        for i, p in enumerate(base_param_list):
            m_base[i] = BETA1 * m_base[i] + (1 - BETA1) * p.grad
            v_base[i] = BETA2 * v_base[i] + (1 - BETA2) * p.grad ** 2
            m_hat = m_base[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_base[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{BASE_STEPS} | 损失：{loss.data:.4f}")

    print(f"基础训练完成。最终损失：{loss.data:.4f}")

    # === 阶段 B：LoRA 适配 ===
    print("\n=== 阶段 B：LoRA 适配 ===")

    lora_adapters = init_lora_adapters()
    lora_param_list = flatten_params(lora_adapters)

    print(f"基础参数（冻结）：{len(base_param_list):,}")
    print(f"LoRA 参数（可训练）：{len(lora_param_list):,}")
    print(f"LoRA 秩：{LORA_RANK}")
    print(f"适配的矩阵：Q、V 投影")

    m_lora = [0.0] * len(lora_param_list)
    v_lora = [0.0] * len(lora_param_list)

    for step in range(LORA_STEPS):
        doc = lora_docs[step % len(lora_docs)]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        keys = [[] for _ in range(N_LAYER)]
        vals = [[] for _ in range(N_LAYER)]

        losses = []
        for pos in range(seq_len):
            # 前向传播使用 LoRA 增强的 Q 和 V 投影
            logits = gpt_forward(tokens[pos], pos, keys, vals, params, lora_adapters)
            probs = softmax(logits)
            losses.append(-safe_log(probs[tokens[pos + 1]]))

        loss = (1.0 / seq_len) * sum(losses)
        loss.backward()

        # 冻结基础模型：在 backward 后将所有基础参数的梯度置零。
        # backward() 将梯度传播通过整个计算图，包括冻结的权重。
        # 我们在这里丢弃那些梯度，确保只有 LoRA 参数被更新。
        # 这是 LoRA 的核心机制：预训练知识保存在 W_frozen 中，
        # 而适配信号专门通过 A 和 B 流动。
        for p in base_param_list:
            p.grad = 0.0

        # 仅更新 LoRA 参数
        lr_t = LORA_LR * (1 - step / LORA_STEPS)
        for i, p in enumerate(lora_param_list):
            m_lora[i] = BETA1 * m_lora[i] + (1 - BETA1) * p.grad
            v_lora[i] = BETA2 * v_lora[i] + (1 - BETA2) * p.grad ** 2
            m_hat = m_lora[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_lora[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{LORA_STEPS} | 损失：{loss.data:.4f}")

    print(f"LoRA 训练完成。最终损失：{loss.data:.4f}")

    # === 结果 ===
    print("\n=== 结果 ===")

    pct = 100 * len(lora_param_list) / len(base_param_list)
    print(f"可训练参数 \u2014 全量微调：{len(base_param_list):,} | "
          f"LoRA：{len(lora_param_list):,}（{pct:.1f}%）")

    # 从基础模型生成（不使用 LoRA 适配器）
    print("\n从基础模型生成（在 A-M 名字上训练）：")
    base_names = generate_names(params, unique_chars, BOS, VOCAB_SIZE, num_samples=5)
    for i, name in enumerate(base_names):
        print(f"  {i + 1}. {name}")

    # 从 LoRA 适配后的模型生成
    print("\n从 LoRA 适配模型生成（适配到 N-Z 名字）：")
    lora_names = generate_names(
        params, unique_chars, BOS, VOCAB_SIZE, lora=lora_adapters, num_samples=5
    )
    for i, name in enumerate(lora_names):
        print(f"  {i + 1}. {name}")

    # 交叉评估：用两个模型在两个拆分上衡量损失。
    # 如果 LoRA 正常工作：
    #   - 基础模型应在 A-M（其训练数据）上表现良好，在 N-Z 上表现较差
    #   - LoRA 适配模型应在 N-Z 上有所改善，同时在 A-M 上不会明显退化
    #    （因为 W_frozen 保留了 A-M 的知识，A@B 只增加了小的扰动）
    loss_base_am = evaluate_loss(base_docs, unique_chars, BOS, VOCAB_SIZE, params)
    loss_base_nz = evaluate_loss(lora_docs, unique_chars, BOS, VOCAB_SIZE, params)
    loss_lora_am = evaluate_loss(
        base_docs, unique_chars, BOS, VOCAB_SIZE, params, lora_adapters
    )
    loss_lora_nz = evaluate_loss(
        lora_docs, unique_chars, BOS, VOCAB_SIZE, params, lora_adapters
    )

    print(f"\nA-M 拆分上的损失 \u2014 基础模型：{loss_base_am:.2f} | LoRA 适配：{loss_lora_am:.2f}")
    print(f"N-Z 拆分上的损失 \u2014 基础模型：{loss_base_nz:.2f} | LoRA 适配：{loss_lora_nz:.2f}")
