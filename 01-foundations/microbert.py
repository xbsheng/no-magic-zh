"""
Transformer 的另一半 —— BERT 如何通过预测掩码 Token 来学习双向表示，
以及编码器为何是解码器的互补。
"""
# 参考文献：Devlin et al., "BERT: Pre-training of Deep Bidirectional Transformers for
# Language Understanding" (2018). https://arxiv.org/abs/1810.04805
# 架构与 microgpt.py 相同（N_EMBD=16、N_HEAD=4、N_LAYER=1），有一个关键区别：
# 没有因果掩码。每个 Token 可以关注所有其他 Token，使模型在预测掩码位置时
# 能同时利用左侧和右侧上下文。

from __future__ import annotations

import math
import os
import random
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构 —— 刻意与 microgpt 保持一致，以进行受控对比。
# 唯一的架构差异是因果注意力 vs. 双向注意力。
N_EMBD = 16  # 嵌入维度（d_model，与 microgpt 相同）
N_HEAD = 4  # 注意力头数
N_LAYER = 1  # Transformer 块数
BLOCK_SIZE = 16  # 最大序列长度（名字较短，16 足够）
HEAD_DIM = N_EMBD // N_HEAD  # 每个头 4 个维度

# 训练参数
LEARNING_RATE = 0.02
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8
NUM_STEPS = 3000

# 提示：BERT 需要比 microgpt（1000）更多的步数，因为每步只有约 25% 的 Token
# 参与损失计算。名字平均约 6 个字符，意味着每个样本只有 1-2 个掩码 Token ——
# 模型每步获得的梯度信号要少得多。

# MLM 参数
MASK_PROB = 0.25  # 每个训练样本中要掩码的 Token 比例
# 提示：BERT 原版使用 15% 掩码率，带 80/10/10 分割（80% [MASK]、10% 随机
# Token、10% 不变）。我们使用 25% 纯 [MASK] —— 高于标准值是为了给微型模型
# 每步更多梯度信号。在玩具规模下，6 个字符名字的 15% 通常只有 1 个 Token。

# 数据参数
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 提示：与 microgpt 相同的约 4,200 个参数。生产级 BERT-base 有 1.1 亿参数，
# 分布在 12 层中。架构的扩展方式完全相同 —— 这个玩具版本在你烧 GPU 集群
# 之前就能证明机制有效。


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

    通过 ._children 和 ._local_grads 跟踪计算历史，
    使得可以通过链式法则计算梯度。每个前向操作存储其局部导数
    （∂out/∂input）作为闭包，然后 backward() 按反向拓扑序
    重放计算图，累积梯度。
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data, children=(), local_grads=()):
        self.data = data
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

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
        """通过反向模式自动微分计算梯度。"""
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
# 此 Value 类完全遵循规范接口。
# 无需针对本脚本的扩展 —— BERT 使用与 GPT 相同的操作
#（注意力、softmax、交叉熵）。差异在于架构层面
#（双向注意力），而非操作层面。
# 详见 docs/autograd-interface.md 了解完整规范。


# === 参数初始化 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """用高斯噪声初始化权重矩阵。"""
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def init_parameters(vocab_size: int) -> dict:
    """初始化所有模型参数：嵌入、注意力、MLP 和 MLM 头。

    与 microgpt 的参数结构完全相同，除了：
    - 没有将投影到词表的语言模型头（那是 microgpt 的自回归头）
    - 取而代之的是 MLM 头，将掩码位置投影到词表预测
    - 实际上矩阵形状相同 —— 区别是概念上的：
      microgpt 预测下一个 Token，BERT 预测被掩码的 Token。
    """
    params = {}

    # Token 嵌入：[vocab_size, n_embd]
    # vocab_size 包含常规字符 + [BOS] + [MASK] 特殊 Token
    params['wte'] = make_matrix(vocab_size, N_EMBD)

    # 位置嵌入：[block_size, n_embd]
    # 与 GPT 相同 —— 编码序列中的绝对位置
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)

    # Transformer 层权重（与 microgpt 结构相同）
    for layer_idx in range(N_LAYER):
        params[f'layer{layer_idx}.attn_wq'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wk'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wv'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wo'] = make_matrix(N_EMBD, N_EMBD)

        params[f'layer{layer_idx}.mlp_fc1'] = make_matrix(4 * N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.mlp_fc2'] = make_matrix(N_EMBD, 4 * N_EMBD)

    # MLM 预测头：将掩码位置的隐藏状态投影到词表 logits
    # 与 microgpt 的 lm_head 形状相同，但仅在掩码位置应用
    params['mlm_head'] = make_matrix(vocab_size, N_EMBD)

    return params


# === 核心运算 ===

def linear(x: list[Value], w: list[list[Value]]) -> list[Value]:
    """矩阵-向量乘法：y = W @ x（无偏置）。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 softmax：将 logits 转换为概率。

    exp 前减去最大值以防止溢出。softmax 具有平移不变性，
    因此不改变结果：softmax(x - c) = softmax(x)，对任意 c 成立。
    """
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm(x: list[Value]) -> list[Value]:
    """均方根归一化：将向量缩放到单位 RMS 幅值。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def safe_log(prob: Value) -> Value:
    """裁剪对数 —— 防止 log(0) 破坏梯度计算。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === BERT 前向传播 ===

def bert_forward(
    token_ids: list[int],
    params: dict,
) -> list[list[Value]]:
    """通过 BERT 编码器的全序列前向传播。

    与 MICROGPT 的关键区别：
    microgpt 使用渐进式 KV 缓存逐个处理 Token，通过隐式构建因果注意力
    （每个 Token 只看到过去的 Token，因为未来的键还不存在）。BERT 同时
    处理所有 Token，并在完整序列上计算注意力 —— 每个 Token 关注所有
    其他 Token，包括它后面的 Token。

    这种双向注意力是 BERT 在理解任务（分类、NER、问答）上表现出色的原因 ——
    它可以利用完整上下文来理解每个 Token。但它无法自回归地生成文本，
    因为训练时看到完整序列意味着它没有"从左到右"生成的概念。

    参数：
        token_ids：完整的整数序列 [seq_len]，可能包含 [MASK] Token
        params：模型权重矩阵

    返回：
        所有位置的隐藏状态，形状 [seq_len][n_embd]
    """
    seq_len = len(token_ids)

    # -- 嵌入层 --
    # 与 GPT 相同：Token 嵌入 + 位置嵌入
    x_seq = []
    for pos, token_id in enumerate(token_ids):
        tok_emb = params['wte'][token_id]
        pos_emb = params['wpe'][pos]
        x_seq.append([t + p for t, p in zip(tok_emb, pos_emb)])

    # 归一化每个位置的嵌入
    x_seq = [rmsnorm(x) for x in x_seq]

    # -- Transformer 层 --
    for layer_idx in range(N_LAYER):
        residuals = [list(x) for x in x_seq]

        # 前置归一化
        x_normed = [rmsnorm(x) for x in x_seq]

        # 同时将所有位置投影到 Q、K、V
        # 这是 BERT 与 microgpt 渐进式方法的分歧点：
        # 我们有完整序列可用，所以一次性投影所有内容。
        all_q = [linear(x, params[f'layer{layer_idx}.attn_wq']) for x in x_normed]
        all_k = [linear(x, params[f'layer{layer_idx}.attn_wk']) for x in x_normed]
        all_v = [linear(x, params[f'layer{layer_idx}.attn_wv']) for x in x_normed]

        # -- 双向多头自注意力 --
        # 对于每个位置，关注所有位置（不仅仅是过去的）
        attn_output = []
        for pos_i in range(seq_len):
            head_outputs = []
            for head in range(N_HEAD):
                head_start = head * HEAD_DIM

                # 当前位置的查询
                q_head = all_q[pos_i][head_start : head_start + HEAD_DIM]

                # 所有位置的键和值 —— 双向部分
                # 在 microgpt 中，此循环仅覆盖位置 0..pos_i（因果）。
                # 在 BERT 中，它覆盖所有位置 0..seq_len-1。
                k_heads = [
                    all_k[pos_j][head_start : head_start + HEAD_DIM]
                    for pos_j in range(seq_len)
                ]
                v_heads = [
                    all_v[pos_j][head_start : head_start + HEAD_DIM]
                    for pos_j in range(seq_len)
                ]

                # 注意力分数：score(q_i, k_j) = (q_i · k_j) / √d_head
                # 包含每个位置 j —— 不掩码未来位置
                attn_logits = [
                    sum(q_head[d] * k_heads[j][d] for d in range(HEAD_DIM))
                    / (HEAD_DIM ** 0.5)
                    for j in range(seq_len)
                ]

                attn_weights = softmax(attn_logits)

                # 所有值向量的加权和
                head_out = [
                    sum(attn_weights[j] * v_heads[j][d] for j in range(seq_len))
                    for d in range(HEAD_DIM)
                ]
                head_outputs.extend(head_out)

            attn_output.append(head_outputs)

        # 投影注意力输出并加上残差
        x_seq = [
            [a + r for a, r in zip(
                linear(attn_out, params[f'layer{layer_idx}.attn_wo']),
                residual
            )]
            for attn_out, residual in zip(attn_output, residuals)
        ]

        # 带残差连接的 MLP
        residuals = [list(x) for x in x_seq]
        x_seq_normed = [rmsnorm(x) for x in x_seq]
        x_seq = [
            [mlp_out + r for mlp_out, r in zip(
                linear(
                    [xi.relu() for xi in linear(x, params[f'layer{layer_idx}.mlp_fc1'])],
                    params[f'layer{layer_idx}.mlp_fc2']
                ),
                residual
            )]
            for x, residual in zip(x_seq_normed, residuals)
        ]

    return x_seq


# === 掩码策略 ===

def apply_masking(
    token_ids: list[int],
    mask_token_id: int,
    mask_prob: float,
) -> tuple[list[int], list[int]]:
    """将一部分 Token 替换为 [MASK] 并返回被掩码的位置。

    BERT 的训练信号仅来自预测掩码位置的原始 Token。未掩码位置不参与
    损失计算 —— 模型必须学习所有 Token 的良好表示，以预测少数被掩码
    的 Token。

    这是关键洞察：通过强制模型使用双向上下文预测缺失 Token，
    BERT 学会了从两个方向捕捉语义的上下文表示。

    返回：
        masked_ids：部分位置被替换为 mask_token_id 的 Token 序列
        masked_positions：应用了掩码的索引（用于损失计算）
    """
    masked_ids = list(token_ids)
    masked_positions = []

    # 仅掩码内容 Token（位置 1..n-2），不掩码 BOS 分隔符。
    # BOS Token 是结构标记而非内容 —— 掩码它们会让模型学习预测分隔符
    # 而非学习字符模式。
    for i in range(1, len(token_ids) - 1):
        if random.random() < mask_prob:
            masked_ids[i] = mask_token_id
            masked_positions.append(i)

    # 确保至少有一个内容位置被掩码（否则没有训练信号）
    if not masked_positions and len(token_ids) > 2:
        pos = random.randint(1, len(token_ids) - 2)
        masked_ids[pos] = mask_token_id
        masked_positions.append(pos)

    return masked_ids, masked_positions


# === 训练循环 ===

if __name__ == "__main__":
    # -- 准备词表和数据 --
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)

    # 从唯一字符构建词表
    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)  # 序列起始/结束 Token
    MASK_TOKEN = len(unique_chars) + 1  # [MASK] 特殊 Token
    VOCAB_SIZE = len(unique_chars) + 2  # 字符 + BOS + MASK

    print(f"已加载 {len(docs)} 个文档")
    print(f"词表：{VOCAB_SIZE} 个 Token（{len(unique_chars)} 个字符 + [BOS] + [MASK]）")

    # 初始化参数
    params = init_parameters(VOCAB_SIZE)

    # 展平参数用于优化器
    param_list = [p for matrix in params.values() for row in matrix for p in row]
    print(f"参数量：{len(param_list):,}")

    # 提示：与 microgpt 相同的参数量（约 4,200，加上 [MASK] 的一个额外嵌入）。
    # 唯一的结构差异是缺少因果掩码。这种受控对比隔离了
    # 双向 vs. 单向注意力的效果。

    # -- 初始化 Adam 优化器状态 --
    m_adam = [0.0] * len(param_list)
    v_adam = [0.0] * len(param_list)

    # -- 训练 --
    print("\n正在训练 BERT（掩码语言建模）...")
    print("=" * 60)

    for step in range(NUM_STEPS):
        doc = docs[step % len(docs)]

        # 分词：[BOS] + 字符 + [BOS]
        original_tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]

        # 截断到 block_size
        if len(original_tokens) > BLOCK_SIZE:
            original_tokens = original_tokens[:BLOCK_SIZE]

        seq_len = len(original_tokens)

        # 应用掩码 —— 将约 15% 的 Token 替换为 [MASK]
        # 模型看到掩码序列，必须预测掩码位置的原始 Token。
        # 这就是 MLM 预训练目标。
        masked_tokens, masked_positions = apply_masking(
            original_tokens, MASK_TOKEN, MASK_PROB
        )

        # 前向传播：一次性处理整个掩码序列
        # 每个位置获得由完整双向上下文信息增强的隐藏状态
        hidden_states = bert_forward(masked_tokens, params)

        # 仅在掩码位置计算损失
        # 这是核心 MLM 损失：-log P(original_token | masked_context)
        # 未掩码位置不参与损失 —— 但它们确实参与注意力计算，
        # 为掩码预测提供上下文。
        losses = []
        for pos in masked_positions:
            # 将掩码位置的隐藏状态投影到词表 logits
            logits = linear(hidden_states[pos], params['mlm_head'])
            probs = softmax(logits)

            # 交叉熵：模型预测原始 Token 的效果如何？
            target = original_tokens[pos]
            loss_t = -safe_log(probs[target])
            losses.append(loss_t)

        if not losses:
            continue

        loss = (1.0 / len(losses)) * sum(losses)

        # -- 反向传播 --
        loss.backward()

        # -- Adam 优化器步骤 --
        lr_t = LEARNING_RATE * (1 - step / NUM_STEPS)

        for i, param in enumerate(param_list):
            m_adam[i] = BETA1 * m_adam[i] + (1 - BETA1) * param.grad
            v_adam[i] = BETA2 * v_adam[i] + (1 - BETA2) * param.grad ** 2

            m_hat = m_adam[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_adam[i] / (1 - BETA2 ** (step + 1))

            param.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            param.grad = 0.0

        # 打印进度
        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{NUM_STEPS:>4} | 损失: {loss.data:.4f}"
                  f" | 掩码 {len(masked_positions)}/{seq_len} 个 Token")

    print(f"\n训练完成。最终损失: {loss.data:.4f}")

    # === 推理：填空 ===
    # BERT 的自然推理模式：给定一个含 [MASK] Token 的序列，
    # 使用完整双向上下文预测空白处的内容。
    #
    # 这与 microgpt 的推理根本不同：
    # - microgpt 从左到右生成，一次一个 Token
    # - BERT 填充掩码位置，使用两侧的上下文
    #
    # 你无法用 BERT 进行开放式生成，因为它需要固定长度的输入
    # 和特定的 [MASK] 位置。它是"填空"模型，
    # 而非"续写"模型。

    print("\n" + "=" * 60)
    print("推理：填空预测")
    print("=" * 60)

    # -- 测试 1：在训练数据样本上评估 --
    # 教学目标是展示模型学习了上下文中的字符模式，
    # 而非记忆特定名字。我们在训练名字的样本上评估。
    print("\n--- 训练数据上的掩码预测 ---")

    eval_correct = 0
    eval_total = 0
    eval_top3_correct = 0
    num_eval = 50

    for eval_idx in range(num_eval):
        name = docs[eval_idx]
        tokens = [BOS] + [unique_chars.index(ch) for ch in name] + [BOS]
        if len(tokens) > BLOCK_SIZE:
            tokens = tokens[:BLOCK_SIZE]
        if len(name) < 3:
            continue

        # 掩码中间字符 —— 需要双向上下文
        mask_char_pos = len(name) // 2
        mask_seq_pos = mask_char_pos + 1
        original_token = tokens[mask_seq_pos]

        masked_tokens = list(tokens)
        masked_tokens[mask_seq_pos] = MASK_TOKEN

        hidden_states = bert_forward(masked_tokens, params)
        logits = linear(hidden_states[mask_seq_pos], params['mlm_head'])
        probs = softmax(logits)

        prob_data = [(i, p.data) for i, p in enumerate(probs) if i < len(unique_chars)]
        prob_data.sort(key=lambda x: x[1], reverse=True)

        if prob_data[0][0] == original_token:
            eval_correct += 1
        if original_token in [p[0] for p in prob_data[:3]]:
            eval_top3_correct += 1
        eval_total += 1

    print(f"  Top-1 准确率：{eval_correct}/{eval_total}"
          f" ({eval_correct / max(eval_total, 1):.1%})")
    print(f"  Top-3 准确率：{eval_top3_correct}/{eval_total}"
          f" ({eval_top3_correct / max(eval_total, 1):.1%})")

    # -- 测试 2：用具体示例展示双向上下文 --
    # 展示改变周围字符会改变预测 ——
    # 证明模型使用了两侧的上下文，而非仅左侧上下文。
    print("\n--- 双向上下文演示 ---")
    print("  相同 [MASK] 位置，不同的周围上下文：\n")

    # 构造掩码位置相同但上下文不同的对
    context_pairs = [
        ("ma_y", "mary"),  # 常见名字模式
        ("ma_k", "mark"),
        ("sa_a", "sara"),
        ("sa_m", "sam" + "m"),  # 填充
        ("an_a", "anna"),
        ("an_e", "ane" + "e"),
    ]

    for display, name in context_pairs:
        tokens = [BOS] + [unique_chars.index(ch) for ch in name] + [BOS]
        if len(tokens) > BLOCK_SIZE:
            tokens = tokens[:BLOCK_SIZE]

        # 找到掩码位置（display 中下划线的位置）
        mask_char_pos = display.index('_')
        mask_seq_pos = mask_char_pos + 1

        masked_tokens = list(tokens)
        masked_tokens[mask_seq_pos] = MASK_TOKEN

        hidden_states = bert_forward(masked_tokens, params)
        logits = linear(hidden_states[mask_seq_pos], params['mlm_head'])
        probs = softmax(logits)

        prob_data = [(i, p.data) for i, p in enumerate(probs) if i < len(unique_chars)]
        prob_data.sort(key=lambda x: x[1], reverse=True)
        top3 = prob_data[:3]

        top3_str = ", ".join(
            f"'{unique_chars[idx]}' ({prob:.3f})" for idx, prob in top3
        )
        print(f"  {display:>8} → top-3: {top3_str}")

    # === 与 MICROGPT 的对比 ===
    # 总结关键的架构和行为差异

    print("\n" + "=" * 60)
    print("BERT vs. GPT 对比")
    print("=" * 60)
    print(f"""
 属性                  | BERT（本脚本）            | GPT（microgpt.py）
 ──────────────────────┼─────────────────────────┼──────────────────────────
 注意力方向            | 双向（全连接）             | 单向（因果）
 训练目标              | 掩码语言模型（填空）       | 下一 Token 预测
 掩码方式              | 25% 随机 [MASK]           | 因果掩码（隐藏未来）
 推理模式              | 填空                      | 从左到右生成
 擅长领域              | 理解、NLU                 | 生成、补全
 Token 处理            | 所有 Token 同时处理        | 一次处理一个 Token
 需要 KV 缓存？        | 否（完整序列）             | 是（渐进式）
 参数量                | ~{len(param_list):,}              | ~4,200
 维度                  | d={N_EMBD}, h={N_HEAD}, L={N_LAYER}          | d=16, h=4, L=1

 关键洞察：唯一的区别是因果掩码。相同的注意力机制、相同的投影、
 相同的 MLP —— 但去除因果约束就把文本生成器变成了文本理解器。
 这就是为什么现代系统经常同时使用两者：编码器（类 BERT）用于理解，
 解码器（类 GPT）用于生成（例如 T5、原始 Transformer）。
""")
