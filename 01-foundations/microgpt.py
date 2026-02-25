"""
从第一性原理出发的自回归语言模型：GPT 学会预测序列中的下一个字符，
仅使用矩阵乘法、注意力机制和梯度下降。
"""
# 参考文献：本实现遵循 GPT-2 架构（Radford et al., 2019），
# 并做了教学简化：用 RMSNorm 代替 LayerNorm，用 ReLU 代替 GELU，
# 无偏置项。算法流程受 Karpathy 的 microgpt.py 启发，但从零重写，
# 并附有全面注释以提高教学清晰度。

from __future__ import annotations

import math
import os
import random
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构
N_EMBD = 16  # 嵌入维度（Transformer 论文中的 d_model）
N_HEAD = 4  # 注意力头数
N_LAYER = 1  # Transformer 块数
BLOCK_SIZE = 16  # 上下文窗口大小（最大序列长度）
HEAD_DIM = N_EMBD // N_HEAD  # 每个注意力头的维度（16/4 = 4）

# 训练参数
LEARNING_RATE = 0.01  # Adam 基础学习率
BETA1 = 0.85  # Adam 一阶矩衰减
BETA2 = 0.99  # Adam 二阶矩衰减
EPS_ADAM = 1e-8  # Adam epsilon（防止除以零）
NUM_STEPS = 1000  # 总训练步数

# 数据参数
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 提示：总共约 4,200 个参数。生产级 GPT 有数十亿参数。架构完全相同
#（注意力就是注意力），但这个微型规模让我们可以在 CPU 上几分钟内完成训练，
# 而非在 GPU 集群上训练数周。


# === 数据加载 ===

def load_data(url: str, filename: str) -> list[str]:
    """下载并解析训练语料库。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)

    with open(filename, "r") as f:
        # 每行是一个文档（名字）。去除空白并过滤空行。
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
        self.data = data  # 标量浮点值
        self.grad = 0.0  # 累积梯度（∂Loss/∂self）
        self._children = children  # 计算图中的父 Value 节点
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
        # 这是经典激活函数 —— microgpt 使用 ReLU，但 tanh 是标准接口的一部分，
        # 供需要它的脚本使用（micrornn、microlora）。
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t ** 2,))

    def exp(self):
        # d(e^x)/dx = e^x
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self):
        # d(log(x))/dx = 1/x
        # 我们假设输入已被裁剪（见下方 safe_log）
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def relu(self):
        # d(relu(x))/dx = 1 if x > 0 else 0
        # ReLU 极其简单：max(0, x)。正输入梯度为 1，否则为 0。
        # 现代 Transformer 常用 GELU，但 ReLU 更易理解，
        # 且产生定性相似的结果。
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def backward(self):
        """通过反向模式自动微分计算梯度。

        构建计算图的拓扑排序，然后使用链式法则反向传播梯度。
        对于复合函数 f(g(h(x)))，链式法则表明 df/dx = (df/dg) * (dg/dh) * (dh/dx)。
        拓扑排序确保在需要 df/dh 之前先计算 df/dg。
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

        # 反向拓扑序：梯度从输出流向输入
        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                # 链式法则：∂Loss/∂child += ∂Loss/∂v * ∂v/∂child
                child.grad += local_grad * v.grad


# --- 本脚本中的自动微分 ---
# 此 Value 类完全遵循规范接口。
# 详见 docs/autograd-interface.md 了解完整规范。


# === 参数初始化 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """用高斯噪声初始化权重矩阵。

    标准差 0.08 是为这个微型模型经验选择的 ——
    更大的模型通常使用 std = 1/sqrt(d_in)（Xavier/Glorot 初始化），
    以防止激活值在深层中爆炸或消失。只有 1 层时，
    初始化的影响较小。
    """
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def init_parameters():
    """初始化所有模型参数：嵌入、注意力和 MLP 权重。

    返回一个以可读名称为键的字典。这就是"state_dict" ——
    训练模型的完整规格。保存这个字典就等于保存了模型。
    """
    params = {}

    # Token 和位置嵌入
    # wte：[vocab_size, n_embd] - 将 Token ID 映射到向量
    # wpe：[block_size, n_embd] - 将位置（0..15）映射到向量
    params['wte'] = make_matrix(VOCAB_SIZE, N_EMBD)
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)

    # 每层权重（我们只有 1 层，但此模式可推广）
    for layer_idx in range(N_LAYER):
        # 注意力权重（Q、K、V 投影和输出投影）
        # 均为方阵 [n_embd, n_embd]
        params[f'layer{layer_idx}.attn_wq'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wk'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wv'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.attn_wo'] = make_matrix(N_EMBD, N_EMBD)

        # MLP 权重（2 层前馈网络，扩展因子为 4）
        # fc1：[n_embd, 4*n_embd] - 扩展，fc2：[4*n_embd, n_embd] - 收缩
        # 4 倍扩展是 GPT 的惯例 —— 让 MLP 有更大容量处理注意力输出，
        # 而无需增加残差流的宽度。
        params[f'layer{layer_idx}.mlp_fc1'] = make_matrix(4 * N_EMBD, N_EMBD)
        params[f'layer{layer_idx}.mlp_fc2'] = make_matrix(N_EMBD, 4 * N_EMBD)

    # 语言模型头：将最终隐藏状态投影到词表 logits
    params['lm_head'] = make_matrix(VOCAB_SIZE, N_EMBD)

    return params


# === 核心运算 ===

def linear(x: list[Value], w: list[list[Value]]) -> list[Value]:
    """矩阵-向量乘法：y = W @ x（无偏置）。

    对于形状为 [n_out, n_in] 的权重矩阵 W 和形状为 [n_in] 的输入向量 x，
    计算形状为 [n_out] 的输出 y，其中每个元素 y[i] = sum_j W[i,j] * x[j]。
    这是神经网络的基本操作：每一层就是 linear() 加上一个非线性函数。
    """
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 softmax：将 logits 转换为概率。

    Softmax 具有平移不变性：softmax(x) = softmax(x - c)，对任意 c 成立。
    我们在 exp() 前减去 max(x) 以防止溢出。没有这一步，大的 logits
    （>700）会导致 exp() 返回 inf，破坏计算。

    数学：softmax(x_i) = exp(x_i) / sum_j exp(x_j)
    稳定版：softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
    """
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm(x: list[Value]) -> list[Value]:
    """均方根归一化：将向量缩放到单位 RMS 幅值。

    RMSNorm 是没有均值中心化或可学习仿射参数的层归一化（Layer Normalization）。
    更少的运算、更少的参数，且经验上效果一样好（用于 LLaMA、Gemma 等最新架构）。

    数学：RMSNorm(x) = x / sqrt(mean(x^2) + eps)
    epsilon（1e-5）在 x 全为零时防止除以零。
    """
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def safe_log(prob: Value) -> Value:
    """裁剪对数，确保损失计算的数值稳定性。

    防止 log(0) 返回 -inf 从而破坏梯度反向传播。
    裁剪到 1e-10 得到 log(1e-10) ≈ -23，这是有限的且保留了梯度信息。
    没有这一步，单个零概率（训练早期可能发生）会杀死整个梯度。

    关键点：我们必须保持 `prob` 作为子节点，以使梯度能流回计算图。
    创建断开连接的 Value(clamped) 会切断梯度路径，阻止模型学习。
    """
    clamped = max(prob.data, 1e-10)
    # 手动构建 log 节点，以 prob 作为子节点，保持图的连通性。
    # d(log(x))/dx = 1/x，在裁剪值处求值以确保稳定性。
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === GPT 前向传播 ===

def gpt_forward(
    token_id: int,
    pos_id: int,
    keys: list[list[list[Value]]],
    values: list[list[list[Value]]],
    params: dict,
) -> list[Value]:
    """通过 GPT 模型的单 Token 前向传播。

    此函数处理位置 `pos_id` 处的一个 Token，并返回词表上的 logits。
    keys 和 values 列表累积 KV 缓存 —— 所有过去 Token 的键/值投影的
    运行历史，让我们无需显式掩码矩阵就能实现因果注意力。

    参数：
        token_id：[0, vocab_size-1] 范围内的整数，标识输入 Token
        pos_id：[0, block_size-1] 范围内的整数，指示序列中的位置
        keys：键的 KV 缓存，形状 [n_layer][seq_len][n_embd]
        values：值的 KV 缓存，形状 [n_layer][seq_len][n_embd]
        params：模型权重矩阵

    返回：
        词表上的 logits（未归一化的对数概率），长度为 vocab_size
    """
    # -- 嵌入层 --
    # 查找该 Token 和位置的学习向量，然后相加。
    # 这是 GPT 的输入表示：tok_emb 编码"是什么"（Token），
    # pos_emb 编码"在哪里"（序列中的位置）。
    tok_emb = params['wte'][token_id]
    pos_emb = params['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]

    # 在送入 Transformer 块前归一化嵌入
    x = rmsnorm(x)

    # -- Transformer 层 --
    for layer_idx in range(N_LAYER):
        # 残差连接模式：x_new = x + f(x)
        # 这条"高速公路"让梯度可以直接反向流过模型，
        # 而无需经过注意力或 MLP，防止梯度消失。
        x_residual = x

        # 前置归一化：在注意力之前归一化（现代架构采用此方式而非后置归一化，
        # 因为它在深层模型中能稳定训练）
        x = rmsnorm(x)

        # -- 多头自注意力 --
        # 将输入投影到查询、键、值
        q = linear(x, params[f'layer{layer_idx}.attn_wq'])
        k = linear(x, params[f'layer{layer_idx}.attn_wk'])
        v = linear(x, params[f'layer{layer_idx}.attn_wv'])

        # 将 k、v 追加到该层的缓存中。这渐进式构建 KV 缓存：
        # 在位置 t，keys[layer_idx] 包含 [k_0, k_1, ..., k_t]。
        keys[layer_idx].append(k)
        values[layer_idx].append(v)

        # 独立处理每个注意力头，然后拼接输出
        x_attn = []
        for head in range(N_HEAD):
            head_start = head * HEAD_DIM

            # 切出该头的 q/k/v 向量部分
            q_head = q[head_start : head_start + HEAD_DIM]
            k_head = [k_t[head_start : head_start + HEAD_DIM] for k_t in keys[layer_idx]]
            v_head = [v_t[head_start : head_start + HEAD_DIM] for v_t in values[layer_idx]]

            # 计算注意力分数：我们应该对每个过去的 Token 给予多少关注？
            # 公式：score(q, k_t) = (q · k_t) / sqrt(d_head)
            # sqrt(d_head) 缩放防止分数随维度增长而变得过大
            #（否则 softmax 会饱和）。
            attn_logits = [
                sum(q_head[j] * k_head[t][j] for j in range(HEAD_DIM)) / (HEAD_DIM ** 0.5)
                for t in range(len(k_head))
            ]

            # 通过 softmax 将分数转换为概率
            attn_weights = softmax(attn_logits)

            # 值的加权和：output[j] = sum_t attn_weights[t] * v[t][j]
            # 这就是"注意力"机制：我们查看所有过去的 Token（通过它们的值向量）
            # 并按相关性（注意力权重）对每个进行加权。
            head_output = [
                sum(attn_weights[t] * v_head[t][j] for t in range(len(v_head)))
                for j in range(HEAD_DIM)
            ]

            x_attn.extend(head_output)

        # 提示：为什么 KV 缓存无需显式掩码就能提供因果掩码 ——
        # 在位置 t，keys[layer_idx] 仅包含位置 0..t 的键，因此注意力分数
        # 循环（range(len(k_head))）自然排除了未来 Token。这种渐进式构建
        # 等价于在批处理设置中应用下三角掩码，但对自回归生成更高效。

        # 将拼接的头输出投影回残差维度
        x = linear(x_attn, params[f'layer{layer_idx}.attn_wo'])

        # 第一个残差连接（围绕注意力）
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x

        # -- MLP（前馈网络）--
        x = rmsnorm(x)
        x = linear(x, params[f'layer{layer_idx}.mlp_fc1'])  # 扩展
        x = [xi.relu() for xi in x]  # 非线性
        x = linear(x, params[f'layer{layer_idx}.mlp_fc2'])  # 收缩

        # 第二个残差连接（围绕 MLP）
        x = [a + b for a, b in zip(x, x_residual)]

    # -- 输出层 --
    # 将最终隐藏状态投影到词表 logits
    logits = linear(x, params['lm_head'])
    return logits


# === 训练循环 ===

if __name__ == "__main__":
    # -- 准备词表和数据 --
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)

    # 从语料库中的唯一字符构建词表
    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)  # 序列起始/结束 Token（附加到字符集后）
    VOCAB_SIZE = len(unique_chars) + 1

    print(f"已加载 {len(docs)} 个文档")
    print(f"词表大小：{VOCAB_SIZE}（字符 + BOS Token）")

    # 知道词表大小后初始化参数
    params = init_parameters()

    # 将所有参数展平为单一列表，用于优化器记录
    param_list = [p for matrix in params.values() for row in matrix for p in row]
    print(f"参数量：{len(param_list):,}\n")

    # -- 初始化 Adam 优化器状态 --
    # m：一阶矩（动量），v：二阶矩（方差）
    # 这些是每参数的运行平均值，帮助 Adam 根据梯度历史
    # 为每个权重单独调整学习率。
    m = [0.0] * len(param_list)
    v = [0.0] * len(param_list)

    # -- 训练 --
    print("正在训练...")
    for step in range(NUM_STEPS):
        # 循环遍历数据集（结合打乱，本质上是 SGD）
        doc = docs[step % len(docs)]

        # 分词：将文档转换为带 BOS 标记的整数序列
        # 格式：[BOS, char_0, char_1, ..., char_n, BOS]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]

        # 截断到 block_size（上下文窗口限制）
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        # 为此序列初始化 KV 缓存（每个文档重新开始）
        keys = [[] for _ in range(N_LAYER)]
        values = [[] for _ in range(N_LAYER)]

        # 计算序列上的损失（每个位置的交叉熵）
        losses = []
        for pos in range(seq_len):
            input_token = tokens[pos]
            target_token = tokens[pos + 1]

            # 前向传播
            logits = gpt_forward(input_token, pos, keys, values, params)

            # 将 logits 转换为概率
            probs = softmax(logits)

            # 负对数似然损失：-log(p(target))
            # 这是分类的交叉熵损失。我们希望模型对实际的下一个 Token
            # 赋予高概率。
            loss_t = -safe_log(probs[target_token])
            losses.append(loss_t)

        # 对序列取平均损失（使损失与文档长度无关）
        loss = (1.0 / seq_len) * sum(losses)

        # -- 反向传播 --
        loss.backward()

        # -- Adam 优化器步骤 --
        # 线性学习率衰减：lr_t = lr_0 * (1 - t/T)
        # 这种"学习率衰减"在损失曲面接近最优值变得更尖锐时防止过冲。
        # 没有衰减，固定步长会导致优化器在最小值附近来回震荡而非收敛。
        lr_t = LEARNING_RATE * (1 - step / NUM_STEPS)

        for i, param in enumerate(param_list):
            # Adam 更新规则：
            # m_t = β1*m_{t-1} + (1-β1)*g_t（动量）
            # v_t = β2*v_{t-1} + (1-β2)*g_t^2（方差）
            # θ_t = θ_{t-1} - lr * m_hat / (sqrt(v_hat) + ε)
            m[i] = BETA1 * m[i] + (1 - BETA1) * param.grad
            v[i] = BETA2 * v[i] + (1 - BETA2) * param.grad ** 2

            # 偏置校正：m 和 v 在早期步骤中偏向零，因为它们初始化为 0。
            # 除以 (1 - β^t) 可以纠正这一偏差。没有偏置校正，
            # 早期更新会太小。
            m_hat = m[i] / (1 - BETA1 ** (step + 1))
            v_hat = v[i] / (1 - BETA2 ** (step + 1))

            # 参数更新
            # epsilon（1e-8）在 v_hat 很小时防止除以零
            param.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)

            # 为下一次迭代清零梯度
            param.grad = 0.0

        # 打印进度
        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{NUM_STEPS:>4} | 损失: {loss.data:.4f}")

    print(f"\n训练完成。最终损失: {loss.data:.4f}\n")

    # === 推理 ===
    # 使用温度缩放采样从训练好的模型生成新样本。
    # 温度控制随机性：越低 = 越确定性，越高 = 越随机。
    TEMPERATURE = 0.5
    NUM_SAMPLES = 20

    print(f"生成 {NUM_SAMPLES} 个样本（温度={TEMPERATURE}）：\n")

    for sample_idx in range(NUM_SAMPLES):
        # 每个样本使用新的 KV 缓存
        keys = [[] for _ in range(N_LAYER)]
        values = [[] for _ in range(N_LAYER)]

        # 从 BOS Token 开始
        token_id = BOS
        generated = []

        for pos in range(BLOCK_SIZE):
            # 前向传播
            logits = gpt_forward(token_id, pos, keys, values, params)

            # 温度缩放：softmax 前将 logits 除以温度
            # 这会使概率分布变尖锐（T < 1）或变平坦（T > 1）。
            # 较低温度使模型更确信（选择高概率 Token），
            # 较高温度使模型更具探索性（更均匀地采样）。
            scaled_logits = [logit / TEMPERATURE for logit in logits]
            probs = softmax(scaled_logits)

            # 从概率分布中采样下一个 Token
            # random.choices 使用概率作为采样权重
            token_id = random.choices(
                range(VOCAB_SIZE),
                weights=[p.data for p in probs]
            )[0]

            # 如果遇到 BOS（序列结束标记）则停止
            if token_id == BOS:
                break

            generated.append(unique_chars[token_id])

        # 打印生成的名字
        print(f"  {sample_idx + 1:>2}. {''.join(generated)}")
