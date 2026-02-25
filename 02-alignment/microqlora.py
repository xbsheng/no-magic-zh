"""
如何用全精度 LoRA（低秩适配）适配器微调（Fine-tuning）一个 4 比特量化（Quantization）模型——
这项技术让大语言模型的微调得以在消费级 GPU 上运行。
"""
# 参考文献：Dettmers et al., "QLoRA: Efficient Finetuning of Quantized Language Models"
# (2023). https://arxiv.org/abs/2305.14314
# 结合了 microquant.py 的量化与 microlora.py 的低秩适配。
# 架构：microgpt 模式（Radford et al., 2019），带有教学性简化。

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构——与 microgpt/microlora 相同，便于跨脚本对比
N_EMBD = 16         # 嵌入（Embedding）维度（d_model）
N_HEAD = 4          # 注意力（Attention）头数
N_LAYER = 1         # Transformer 块数
BLOCK_SIZE = 16     # 上下文窗口长度
HEAD_DIM = N_EMBD // N_HEAD  # 4

# LoRA（低秩适配）超参数
LORA_RANK = 2       # 适配矩阵的秩（r << d_model）
# 与 microlora 相同的秩——适配机制是一样的，区别在于
# 基础权重（Weight）是量化的而非全精度的。

# 量化参数
QUANT_BITS = 4      # 基础权重的 INT4 量化
BLOCK_SIZE_QUANT = 8  # 量化块大小（每组的权重数）
# NF4 按块量化——每个 BLOCK_SIZE_QUANT 个权重的块共享一个
# 缩放因子。更小的块 = 更好的精度但更多的开销。

# 训练（Training）——基础模型预训练（全精度）
BASE_LR = 0.01
BASE_STEPS = 800

# 训练——QLoRA 微调
QLORA_LR = 0.01
QLORA_STEPS = 500

# 共享优化器（Optimizer）常量
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8

# 数据参数
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 提示：在玩具规模（16x16 权重矩阵）下，INT4 量化几乎无关紧要——
# 内存节省不可见。在生产规模（4096x4096 及更大）下，INT4
# 将内存削减 8 倍（32 位 → 4 位），使 7B 模型能在单块 16GB GPU 上运行。
# 算法完全相同；节省量与模型大小成正比。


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
# 严格遵循标准接口。QLoRA 的梯度通过 LoRA 适配器（全精度 Value 对象）流动，
# 而基础权重是没有自动微分的量化整数。反量化操作从量化数据创建 Value 对象，
# 使梯度能通过 LoRA 路径流动，但不通过基础权重。
# 完整规范请参见 docs/autograd-interface.md。


# === 量化引擎 ===

def compute_nf4_levels() -> list[float]:
    """计算 16 个 NormalFloat4 量化级别。

    NF4 是 QLoRA 论文中的量化方案。与将 INT4 级别均匀分布在 [-max, +max] 不同，
    NF4 将级别放置在正态分布的分位数上——在零附近（大多数权重聚集的地方）放置
    更多级别，在极端值处放置更少。

    为什么这很重要：神经网络权重近似服从正态分布。均匀量化将一半的级别
    浪费在很少权重使用的极端值上。NF4 将精度集中在密度最高的地方，
    最小化量化误差。

    16 个级别（-8..+7 映射为浮点数）是从 N(0,1) 分位数预计算的。
    """
    # 计算标准正态分布的分位数。
    # 对于 4 比特量化，我们有 16 个级别（0..15）。
    # 每个级别映射到其分位数范围的中点。
    num_levels = 2 ** QUANT_BITS  # 16

    # 使用标准正态分布的逆 CDF（分位数函数）。
    # 我们使用 Beasley-Springer-Moro 算法来近似。
    def norm_quantile(p: float) -> float:
        """近似的正态逆 CDF（百分位点函数）。"""
        # 0.5 < p < 1.0 的有理近似
        # 对于 p < 0.5，利用对称性：Φ^-1(p) = -Φ^-1(1-p)
        if p < 0.5:
            return -norm_quantile(1 - p)
        if p >= 1.0:
            return 4.0
        if p <= 0.0:
            return -4.0
        # Abramowitz and Stegun 近似 26.2.23
        t = math.sqrt(-2.0 * math.log(1 - p))
        c0, c1, c2 = 2.515517, 0.802853, 0.010328
        d1, d2, d3 = 1.432788, 0.189269, 0.001308
        return t - (c0 + c1 * t + c2 * t * t) / (1 + d1 * t + d2 * t * t + d3 * t * t * t)

    # 将级别放在分位数中点：级别 i 对应 N(0,1) 的
    # 第 (i/16) 和第 ((i+1)/16) 分位数之间的中点。
    levels = []
    for i in range(num_levels):
        # 第 i 个区间的分位数中点
        p_lo = i / num_levels
        p_hi = (i + 1) / num_levels
        p_mid = (p_lo + p_hi) / 2
        levels.append(norm_quantile(p_mid))

    return levels


# 预计算 NF4 级别（在所有量化操作中是常量）
NF4_LEVELS = compute_nf4_levels()


def quantize_block_nf4(weights: list[float]) -> tuple[list[int], float]:
    """将一组浮点权重量化为 NF4 整数。

    量化过程：
    1. 计算块的绝对最大值（缩放因子）
    2. 将权重除以 absmax 归一化到 [-1, 1]
    3. 将每个归一化权重映射到最近的 NF4 级别
    4. 存储整数索引（0..15）和缩放因子

    返回：(quantized_indices, scale)
    """
    if not weights:
        return [], 1.0

    # 缩放因子：将权重范围映射到 [-1, 1]
    absmax = max(abs(w) for w in weights)
    scale = absmax if absmax > 0 else 1.0

    # 量化：为每个归一化权重找到最近的 NF4 级别
    indices = []
    for w in weights:
        normalized = w / scale
        # 找到最近的 NF4 级别
        best_idx = 0
        best_dist = abs(normalized - NF4_LEVELS[0])
        for idx in range(1, len(NF4_LEVELS)):
            dist = abs(normalized - NF4_LEVELS[idx])
            if dist < best_dist:
                best_dist = dist
                best_idx = idx
        indices.append(best_idx)

    return indices, scale


def dequantize_block_nf4(indices: list[int], scale: float) -> list[float]:
    """从 NF4 索引和缩放因子重建浮点权重。

    dequant(idx) = NF4_LEVELS[idx] * scale

    重建是有损的——每个权重被四舍五入到最近的 NF4 级别。
    量化误差是原始权重与重建权重之间的差值。
    """
    return [NF4_LEVELS[idx] * scale for idx in indices]


def quantize_matrix(matrix: list[list[float]]) -> list[list[tuple[list[int], float]]]:
    """使用分块 NF4 量化权重矩阵。

    每行被分成 BLOCK_SIZE_QUANT 个权重的块。每个块有自己的
    缩放因子。更小的块 = 更多缩放因子 = 更多开销但更好的精度。
    生产环境的 QLoRA 使用块大小 64。

    返回一个结构，其中每个元素是每块的 (quantized_indices, scale)。
    """
    quantized_rows = []
    for row in matrix:
        blocks = []
        for start in range(0, len(row), BLOCK_SIZE_QUANT):
            block = row[start: start + BLOCK_SIZE_QUANT]
            indices, scale = quantize_block_nf4(block)
            blocks.append((indices, scale))
        quantized_rows.append(blocks)
    return quantized_rows


def dequantize_matrix_to_values(
    quantized: list[list[tuple[list[int], float]]]
) -> list[list[Value]]:
    """将矩阵反量化为 Value 对象，用于前向传播计算。

    核心 QLoRA 模式：在前向传播期间，量化的基础权重被即时反量化为
    全精度 Value。这些 Value 参与前向计算，但它们的梯度不会被累积
    （我们从不更新基础权重）。只有 LoRA 适配器权重接收梯度更新。

    这种"前向传播中反量化"的模式是 QLoRA 工作的关键：模型在计算时
    以全精度运行（保持精度），同时以 4 比特精度存储权重（节省内存）。
    LoRA 适配器提供可训练的路径。
    """
    rows = []
    for quant_row in quantized:
        row_values = []
        for indices, scale in quant_row:
            floats = dequantize_block_nf4(indices, scale)
            # 这些 Value 在每次前向传播中重新创建——没有持久梯度
            row_values.extend([Value(f) for f in floats])
        rows.append(row_values)
    return rows


# === 双重量化 ===

def double_quantize_scales(scales: list[float], bits: int = 8) -> tuple[list[int], float]:
    """量化缩放因子本身——双重量化中的"双重"。

    在标准分块量化中，每个块存储一个 FP32 缩放因子（4 字节）。
    当有许多小块时，这些缩放因子会累积。双重量化将它们压缩为 INT8，
    将每块的开销从 4 字节减少到 1 字节。

    在我们的玩具规模下这节省的内存可以忽略不计，但在生产规模下有数百万个块时，
    双重量化每个参数节省约 0.37 比特（来自 QLoRA 论文）。
    """
    if not scales:
        return [], 1.0

    num_levels = 2 ** bits  # INT8 为 256
    absmax = max(abs(s) for s in scales)
    meta_scale = absmax if absmax > 0 else 1.0

    quantized = []
    for s in scales:
        # 映射到 [0, num_levels-1] 范围
        normalized = s / meta_scale
        idx = int(round((normalized + 1) * (num_levels - 1) / 2))
        idx = max(0, min(num_levels - 1, idx))
        quantized.append(idx)

    return quantized, meta_scale


# === 核心运算 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """用高斯噪声初始化权重矩阵。"""
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def make_lora_pair(d_out: int, d_in: int, rank: int) -> tuple[list[list[Value]], list[list[Value]]]:
    """初始化 LoRA 适配器对 (B, A)，带适当的缩放。

    LoRA 将权重更新 ΔW 分解为两个低秩矩阵：ΔW = B @ A
    其中 A: [rank, d_in]，B: [d_out, rank]。

    B 初始化为零，使模型初始时与基础模型完全相同。
    A 用小的随机值初始化以打破对称性。
    """
    lora_B = [[Value(random.gauss(0, 0.01)) for _ in range(d_in)] for _ in range(rank)]
    lora_A = [[Value(0.0) for _ in range(rank)] for _ in range(d_out)]
    return lora_B, lora_A


def linear(x: list[Value], w: list[list[Value]]) -> list[Value]:
    """矩阵-向量乘法：y = W @ x（无偏置）。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def qlora_linear(
    x: list[Value],
    quantized_base: list[list[tuple[list[int], float]]],
    lora_B: list[list[Value]],
    lora_A: list[list[Value]],
) -> list[Value]:
    """QLoRA 前向：反量化的基础权重 + 全精度 LoRA 适配器。

    y = dequant(W_base) @ x + (A @ (B @ x)) * (α/r)

    这是核心 QLoRA 操作。基础权重矩阵以 INT4 存储，在前向传播中即时反量化为
    浮点数。LoRA 适配器 (B @ A) 是全精度的，在训练中接收所有梯度更新。

    反量化的基础权重引入量化噪声但没有可训练参数。
    LoRA 适配器既补偿量化误差，又适配新任务。
    """
    # 将基础权重反量化为 Value（每次传播重新创建，无持久梯度）
    base_w = dequantize_matrix_to_values(quantized_base)
    base_out = linear(x, base_w)

    # LoRA 路径：B 向下投影到秩，A 向上投影回来
    # B: [rank, d_in] @ x: [d_in] → [rank]
    lora_hidden = linear(x, lora_B)
    # A: [d_out, rank] @ hidden: [rank] → [d_out]
    lora_out = linear(lora_hidden, lora_A)

    # 求和基础输出和适配器输出
    return [b + l for b, l in zip(base_out, lora_out)]


def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax。"""
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm(x: list[Value]) -> list[Value]:
    """均方根归一化。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def safe_log(prob: Value) -> Value:
    """裁剪的对数，用于数值稳定性。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === 模型定义 ===

def init_parameters(vocab_size: int) -> dict:
    """初始化全精度模型参数（用于预训练）。"""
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


def init_qlora_adapters() -> dict:
    """初始化 Q 和 V 投影的 LoRA 适配器（与 microlora 相同）。"""
    lora = {}
    for layer_idx in range(N_LAYER):
        lora_q_B, lora_q_A = make_lora_pair(N_EMBD, N_EMBD, LORA_RANK)
        lora_v_B, lora_v_A = make_lora_pair(N_EMBD, N_EMBD, LORA_RANK)
        lora[f'layer{layer_idx}.lora_q_B'] = lora_q_B
        lora[f'layer{layer_idx}.lora_q_A'] = lora_q_A
        lora[f'layer{layer_idx}.lora_v_B'] = lora_v_B
        lora[f'layer{layer_idx}.lora_v_A'] = lora_v_A
    return lora


# === GPT 前向传播 ===

def gpt_forward_full(
    token_id: int, pos_id: int,
    keys: list, values: list,
    params: dict,
) -> list[Value]:
    """标准全精度前向传播（用于预训练）。"""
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


def gpt_forward_qlora(
    token_id: int, pos_id: int,
    keys: list, values: list,
    quant_params: dict,
    lora: dict,
    embed_params: dict,
) -> list[Value]:
    """QLoRA 前向传播：量化基础权重 + 全精度 LoRA 适配器。

    基础权重（注意力、MLP）以 NF4 存储，在前向传播中反量化。
    嵌入和语言模型头保持全精度（它们是查找表，不是矩阵乘法）。
    Q 和 V 投影上的 LoRA 适配器接收所有梯度更新。

    这是核心 QLoRA 模式：
    1. 嵌入：全精度（查找，量化无益处）
    2. 注意力 Q：dequant(W_q) @ x + LoRA_q(x)  ← 通过 LoRA 可训练
    3. 注意力 K：dequant(W_k) @ x                ← 冻结，量化
    4. 注意力 V：dequant(W_v) @ x + LoRA_v(x)  ← 通过 LoRA 可训练
    5. 注意力 O：dequant(W_o) @ x                ← 冻结，量化
    6. MLP fc1/fc2：dequant(W) @ x                ← 冻结，量化
    7. 语言模型头：全精度（输出投影）
    """
    tok_emb = embed_params['wte'][token_id]
    pos_emb = embed_params['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm(x)

    for layer_idx in range(N_LAYER):
        x_residual = x
        x = rmsnorm(x)

        # Q 和 V 使用 QLoRA：反量化基础 + LoRA 适配器
        q = qlora_linear(
            x,
            quant_params[f'layer{layer_idx}.attn_wq'],
            lora[f'layer{layer_idx}.lora_q_B'],
            lora[f'layer{layer_idx}.lora_q_A'],
        )
        v_proj = qlora_linear(
            x,
            quant_params[f'layer{layer_idx}.attn_wv'],
            lora[f'layer{layer_idx}.lora_v_B'],
            lora[f'layer{layer_idx}.lora_v_A'],
        )

        # K 和 O：仅反量化基础（无 LoRA）
        k_base = dequantize_matrix_to_values(quant_params[f'layer{layer_idx}.attn_wk'])
        k = linear(x, k_base)
        keys[layer_idx].append(k)
        values[layer_idx].append(v_proj)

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

        o_base = dequantize_matrix_to_values(quant_params[f'layer{layer_idx}.attn_wo'])
        x = linear(x_attn, o_base)
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x

        x = rmsnorm(x)
        fc1_base = dequantize_matrix_to_values(quant_params[f'layer{layer_idx}.mlp_fc1'])
        x = linear(x, fc1_base)
        x = [xi.relu() for xi in x]
        fc2_base = dequantize_matrix_to_values(quant_params[f'layer{layer_idx}.mlp_fc2'])
        x = linear(x, fc2_base)
        x = [a + b for a, b in zip(x, x_residual)]

    return linear(x, embed_params['lm_head'])


# === 训练 ===

if __name__ == "__main__":
    start_time = time.time()

    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)

    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1

    # 拆分数据：前 80% 用于预训练，后 20% 用于 QLoRA 微调
    # 这对应 microlora 的拆分——在通用数据上预训练，在特定子集上适配
    split_point = int(len(docs) * 0.8)
    pretrain_docs = docs[:split_point]
    finetune_docs = docs[split_point:]

    print(f"词汇表：{VOCAB_SIZE} 个 Token（{len(unique_chars)} 个字符 + BOS）")
    print(f"预训练：{len(pretrain_docs)} 个名字 | 微调：{len(finetune_docs)} 个名字")

    # === 阶段 1：预训练基础模型（全精度）===
    print(f"\n{'=' * 60}")
    print("阶段 1：预训练基础模型（全精度）")
    print(f"{'=' * 60}")

    params = init_parameters(VOCAB_SIZE)
    param_list = [p for matrix in params.values() for row in matrix for p in row]
    print(f"参数量：{len(param_list):,}（全部 FP32）")

    m_adam = [0.0] * len(param_list)
    v_adam = [0.0] * len(param_list)

    for step in range(BASE_STEPS):
        doc = pretrain_docs[step % len(pretrain_docs)]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        keys = [[] for _ in range(N_LAYER)]
        vals = [[] for _ in range(N_LAYER)]

        losses = []
        for pos in range(seq_len):
            logits = gpt_forward_full(tokens[pos], pos, keys, vals, params)
            probs = softmax(logits)
            loss_t = -safe_log(probs[tokens[pos + 1]])
            losses.append(loss_t)

        loss = (1.0 / seq_len) * sum(losses)
        loss.backward()

        lr_t = BASE_LR * (1 - step / BASE_STEPS)
        for i, p in enumerate(param_list):
            m_adam[i] = BETA1 * m_adam[i] + (1 - BETA1) * p.grad
            v_adam[i] = BETA2 * v_adam[i] + (1 - BETA2) * p.grad ** 2
            m_hat = m_adam[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_adam[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        if (step + 1) % 200 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{BASE_STEPS} | 损失：{loss.data:.4f}")

    pretrain_time = time.time() - start_time
    print(f"\n预训练完成（{pretrain_time:.1f}s）。最终损失：{loss.data:.4f}")

    # === 阶段 2：量化基础模型 ===
    print(f"\n{'=' * 60}")
    print("阶段 2：将基础权重量化为 NF4（4 比特）")
    print(f"{'=' * 60}")

    # 提取浮点权重并量化注意力/MLP 矩阵
    # 嵌入和语言模型头保持全精度（它们是查找表）
    quant_params = {}
    embed_params = {'wte': params['wte'], 'wpe': params['wpe'], 'lm_head': params['lm_head']}

    total_weights = 0
    total_quant_error = 0.0

    for key, matrix in params.items():
        if key in ('wte', 'wpe', 'lm_head'):
            continue  # 跳过嵌入

        # 提取浮点值
        float_matrix = [[v.data for v in row] for row in matrix]

        # 量化为 NF4
        quantized = quantize_matrix(float_matrix)
        quant_params[key] = quantized

        # 衡量量化误差
        for row_idx, row in enumerate(float_matrix):
            for block_idx, (indices, scale) in enumerate(quantized[row_idx]):
                start = block_idx * BLOCK_SIZE_QUANT
                dequantized = dequantize_block_nf4(indices, scale)
                for j, (orig, deq) in enumerate(zip(row[start:start + len(dequantized)], dequantized)):
                    total_quant_error += (orig - deq) ** 2
                    total_weights += 1

    rmse = math.sqrt(total_quant_error / max(total_weights, 1))
    print(f"  已量化 {total_weights} 个权重为 NF4")
    print(f"  量化 RMSE：{rmse:.6f}")
    print(f"  块大小：每个缩放因子 {BLOCK_SIZE_QUANT} 个权重")

    # 缩放因子的双重量化
    all_scales = []
    for key, quant_matrix in quant_params.items():
        for quant_row in quant_matrix:
            for _, scale in quant_row:
                all_scales.append(scale)

    dq_indices, dq_meta_scale = double_quantize_scales(all_scales)
    print(f"  缩放因子：{len(all_scales)} 个（双重量化为 INT8）")

    # 内存对比
    fp32_bytes = total_weights * 4  # 每个 float32 4 字节
    nf4_bytes = total_weights * 0.5  # 每个 4 比特值 0.5 字节
    scale_bytes = len(all_scales) * 4  # 每个缩放因子 4 字节（双重量化前）
    dq_scale_bytes = len(all_scales) * 1 + 4  # 每个 INT8 1 字节 + 4 字节元缩放

    print(f"\n  内存对比（仅注意力 + MLP 权重）：")
    print(f"    FP32：          {fp32_bytes:>6} 字节")
    print(f"    NF4：           {nf4_bytes:>6.0f} 字节 + {scale_bytes} 缩放字节"
          f" = {nf4_bytes + scale_bytes:.0f} 字节")
    print(f"    NF4 + 双重量化：{nf4_bytes:>6.0f} 字节 + {dq_scale_bytes} 缩放字节"
          f" = {nf4_bytes + dq_scale_bytes:.0f} 字节")
    print(f"    压缩比：        {fp32_bytes / (nf4_bytes + dq_scale_bytes):.1f}x")

    # 提示：在玩具规模下压缩比较温和（约 3-4x），因为缩放因子开销占主导。
    # 在生产规模下，使用大权重矩阵和 block_size=64，比率接近理论上的 8x（32 位 → 4 位）。

    # === 阶段 3：QLoRA 微调 ===
    print(f"\n{'=' * 60}")
    print("阶段 3：QLoRA 微调（INT4 基础 + FP32 LoRA 适配器）")
    print(f"{'=' * 60}")

    # 初始化 LoRA 适配器（全精度，可训练）
    lora = init_qlora_adapters()
    lora_param_list = [p for matrix in lora.values() for row in matrix for p in row]
    print(f"  基础模型权重：{total_weights}（冻结，NF4）")
    print(f"  LoRA 适配器参数：{len(lora_param_list)}（可训练，FP32）")
    print(f"  可训练比例：{len(lora_param_list) / max(total_weights, 1):.1%}")

    # 嵌入参数也需要放在可训练列表中用于梯度置零
    embed_param_list = [p for key in ('wte', 'wpe', 'lm_head')
                        for row in embed_params[key] for p in row]

    # 仅 LoRA 参数的 Adam 状态（基础权重已冻结）
    m_lora = [0.0] * len(lora_param_list)
    v_lora = [0.0] * len(lora_param_list)

    qlora_start = time.time()

    for step in range(QLORA_STEPS):
        doc = finetune_docs[step % len(finetune_docs)]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        keys = [[] for _ in range(N_LAYER)]
        vals = [[] for _ in range(N_LAYER)]

        losses = []
        for pos in range(seq_len):
            logits = gpt_forward_qlora(
                tokens[pos], pos, keys, vals, quant_params, lora, embed_params
            )
            probs = softmax(logits)
            loss_t = -safe_log(probs[tokens[pos + 1]])
            losses.append(loss_t)

        loss = (1.0 / seq_len) * sum(losses)
        loss.backward()

        # 仅更新 LoRA 参数（基础权重保持冻结和量化）
        lr_t = QLORA_LR * (1 - step / QLORA_STEPS)
        for i, p in enumerate(lora_param_list):
            m_lora[i] = BETA1 * m_lora[i] + (1 - BETA1) * p.grad
            v_lora[i] = BETA2 * v_lora[i] + (1 - BETA2) * p.grad ** 2
            m_hat = m_lora[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_lora[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        # 将嵌入参数的梯度置零（它们会累积但我们不通过 LoRA 路径更新它们
        # ——在生产环境的 QLoRA 中，嵌入可以选择性地训练）
        for p in embed_param_list:
            p.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{QLORA_STEPS} | 损失：{loss.data:.4f}")

    qlora_time = time.time() - qlora_start
    print(f"\nQLoRA 微调完成（{qlora_time:.1f}s）。最终损失：{loss.data:.4f}")

    # === 推理 ===
    print(f"\n{'=' * 60}")
    print("推理：QLoRA 适配后的模型")
    print(f"{'=' * 60}")

    TEMPERATURE = 0.5
    NUM_SAMPLES = 15

    print(f"\n生成 {NUM_SAMPLES} 个样本（temperature={TEMPERATURE}）：\n")

    for sample_idx in range(NUM_SAMPLES):
        keys = [[] for _ in range(N_LAYER)]
        vals = [[] for _ in range(N_LAYER)]

        token_id = BOS
        generated = []

        for pos in range(BLOCK_SIZE):
            logits = gpt_forward_qlora(
                token_id, pos, keys, vals, quant_params, lora, embed_params
            )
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

    # === 总结 ===
    total_time = time.time() - start_time
    print(f"\n{'=' * 60}")
    print("QLORA 总结")
    print(f"{'=' * 60}")
    print(f"""
  阶段                     | 时间      | 详情
  ───────────────────────┼───────────┼──────────────────────────────
  预训练（FP32）           | {pretrain_time:>6.1f}s   | {BASE_STEPS} 步，全部 {len(param_list):,} 个参数
  量化（FP32→NF4）        | <0.1s     | {total_weights} 个权重，RMSE={rmse:.6f}
  QLoRA 微调              | {qlora_time:>6.1f}s   | {QLORA_STEPS} 步，仅 {len(lora_param_list)} 个 LoRA 参数
  总计                     | {total_time:>6.1f}s   |

  QLoRA 实现了什么：
    1. 基础权重压缩为 4 比特（{fp32_bytes} → {nf4_bytes + dq_scale_bytes:.0f} 字节）
    2. 微调仅训练 {len(lora_param_list)} 个参数（基础的 {len(lora_param_list) / max(total_weights, 1):.1%}）
    3. 保持全精度计算（前向传播中反量化）
    4. 梯度仅通过 LoRA 适配器流动（基础保持冻结）

  交叉参考：
    - microlora.py:  FP32 基础 + LoRA 适配器（无量化）
    - microquant.py: 量化模型，无微调（仅训练后量化）
    - microqlora.py: 量化基础 + LoRA 微调（本脚本，两者兼得）
""")
