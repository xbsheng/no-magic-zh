"""
如何以最小质量损失将模型缩小 4 倍——INT8 和 INT4 权重量化（Quantization）背后的
数学原理，端到端演示：训练、量化、反量化、对比。
"""
# 参考文献：Dettmers 等人，"LLM.int8(): 8-bit Matrix Multiplication for Transformers
# at Scale"（2022）。https://arxiv.org/abs/2208.07339
# 另见：Frantar 等人，"GPTQ: Accurate Post-Training Quantization for Generative
# Pre-trained Transformers"（2022）。https://arxiv.org/abs/2210.17323

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构（与 microgpt 一致）
N_EMBD = 16
N_HEAD = 4
N_LAYER = 1
BLOCK_SIZE = 16
HEAD_DIM = N_EMBD // N_HEAD  # 4

# 训练参数
LEARNING_RATE = 0.01
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8
NUM_STEPS = 800

# 数据参数
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 提示：800 步（相比 microgpt 的 1000 步）已足够，因为本脚本重点是
# 量化而非推进训练损失。我们需要一个收敛的模型，而非最优模型。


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
    """带反向模式自动微分的标量值。

    通过 ._children 和 ._local_grads 跟踪计算历史，使梯度（Gradient）
    能通过链式法则计算。每个前向操作存储其局部导数 (dout/dinput)，
    然后 backward() 按反向拓扑序重放计算图，累积梯度。
    """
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

    def __neg__(self): return self * -1
    def __radd__(self, other): return self + other
    def __sub__(self, other): return self + (-other)
    def __rsub__(self, other): return other + (-self)
    def __rmul__(self, other): return self * other
    def __truediv__(self, other): return self * (other ** -1)
    def __rtruediv__(self, other): return other * (self ** -1)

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
        """通过计算图的拓扑排序进行反向模式自动微分。"""
        topo, visited = [], set()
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
# 参见 docs/autograd-interface.md 获取完整规范。
# 自动微分仅用于训练。量化和推理使用纯浮点数。


# === 参数初始化 ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    """高斯初始化的权重矩阵。std=0.08 适合此小模型。"""
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


# === 核心操作（自动微分版）===

def linear(x: list[Value], w: list[list[Value]]) -> list[Value]:
    """y = W @ x。神经网络的基本操作。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def softmax(logits: list[Value]) -> list[Value]:
    """稳定 Softmax：exp(x - max(x)) / sum(exp(x_j - max(x_j)))。"""
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm(x: list[Value]) -> list[Value]:
    """RMSNorm(x) = x / sqrt(mean(x^2) + eps)。无可学习仿射参数。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


def safe_log(prob: Value) -> Value:
    """裁剪对数，防止 log(0) = -inf 导致梯度崩溃。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === 核心操作（纯浮点版——用于量化推理）===
# 量化后，权重被反量化回浮点数。这些函数镜像自动微分版本，
# 但操作原始浮点数——无梯度跟踪，因为量化模型仅用于推理。

def linear_float(x: list[float], w: list[list[float]]) -> list[float]:
    """y = W @ x，使用纯浮点数。用于量化后推理。"""
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]


def softmax_float(logits: list[float]) -> list[float]:
    """纯浮点 logits 的稳定 Softmax。"""
    max_val = max(logits)
    exp_vals = [math.exp(v - max_val) for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def rmsnorm_float(x: list[float]) -> list[float]:
    """纯浮点数的 RMSNorm。"""
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


# === GPT 前向传播（自动微分版）===

def gpt_forward(
    token_id: int, pos_id: int,
    keys: list[list[list[Value]]], values: list[list[list[Value]]],
    params: dict,
) -> list[Value]:
    """GPT 的单 Token（词元）前向传播。返回词表 logits。"""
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
            q_h = q[hs:hs + HEAD_DIM]
            k_h = [k_t[hs:hs + HEAD_DIM] for k_t in keys[layer_idx]]
            v_h = [v_t[hs:hs + HEAD_DIM] for v_t in values[layer_idx]]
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


# === GPT 前向传播（纯浮点版——用于量化推理）===
# 结构与 gpt_forward 完全相同，但操作反量化的浮点权重。
# 此分离将自动微分开销排除在量化评估路径之外。

def gpt_forward_float(
    token_id: int, pos_id: int,
    keys: list[list[list[float]]], values: list[list[list[float]]],
    float_params: dict[str, list[list[float]]],
) -> list[float]:
    """纯浮点权重的单 Token 前向传播。无梯度跟踪。"""
    tok_emb = float_params['wte'][token_id]
    pos_emb = float_params['wpe'][pos_id]
    x = [t + p for t, p in zip(tok_emb, pos_emb)]
    x = rmsnorm_float(x)

    for layer_idx in range(N_LAYER):
        x_residual = x
        x = rmsnorm_float(x)
        q = linear_float(x, float_params[f'layer{layer_idx}.attn_wq'])
        k = linear_float(x, float_params[f'layer{layer_idx}.attn_wk'])
        v = linear_float(x, float_params[f'layer{layer_idx}.attn_wv'])
        keys[layer_idx].append(k)
        values[layer_idx].append(v)

        x_attn: list[float] = []
        for head in range(N_HEAD):
            hs = head * HEAD_DIM
            q_h = q[hs:hs + HEAD_DIM]
            k_h = [k_t[hs:hs + HEAD_DIM] for k_t in keys[layer_idx]]
            v_h = [v_t[hs:hs + HEAD_DIM] for v_t in values[layer_idx]]
            attn_logits = [
                sum(q_h[j] * k_h[t][j] for j in range(HEAD_DIM)) / (HEAD_DIM ** 0.5)
                for t in range(len(k_h))
            ]
            attn_weights = softmax_float(attn_logits)
            head_out = [
                sum(attn_weights[t] * v_h[t][j] for t in range(len(v_h)))
                for j in range(HEAD_DIM)
            ]
            x_attn.extend(head_out)

        x = linear_float(x_attn, float_params[f'layer{layer_idx}.attn_wo'])
        x = [a + b for a, b in zip(x, x_residual)]
        x_residual = x
        x = rmsnorm_float(x)
        x = linear_float(x, float_params[f'layer{layer_idx}.mlp_fc1'])
        x = [max(0.0, xi) for xi in x]  # 纯浮点 ReLU
        x = linear_float(x, float_params[f'layer{layer_idx}.mlp_fc2'])
        x = [a + b for a, b in zip(x, x_residual)]

    return linear_float(x, float_params['lm_head'])


# === 量化函数 ===
# 量化将连续浮点权重映射到离散整数网格。
# 核心洞察：神经网络权重近似正态分布且幅度较小。大多数值聚集在零附近，
# 因此映射到 [-127, +127]（INT8）或 [-8, +7]（INT4）损失的信息
# 出奇地少。网络的非线性和冗余吸收了舍入误差。

def quantize_absmax_int8(weights_float: list[list[float]]) -> tuple[list[list[int]], float]:
    """Absmax 量化：scale = max(|W|) / 127, q = round(W / scale)。

    将浮点范围 [-max|W|, +max|W|] 映射到整数范围 [-127, +127]。
    关于零对称——假设权重分布大致以零为中心。
    这是最简单的量化方案，也是所有其他方案的基线。

    数学：q_i = clamp(round(w_i / s), -127, 127)  其中 s = max(|W|) / 127
    反量化：w_hat_i = q_i * s
    """
    max_abs = max(abs(w) for row in weights_float for w in row)
    if max_abs == 0:
        return [[0] * len(row) for row in weights_float], 1.0
    scale = max_abs / 127.0
    quantized = [[max(-127, min(127, round(w / scale))) for w in row] for row in weights_float]
    return quantized, scale


def quantize_absmax_int4(weights_float: list[list[float]]) -> tuple[list[list[int]], float]:
    """INT4 量化：映射到 [-8, +7]（4 位有符号整数范围）。

    相比 float32 压缩 8 倍。量化网格比 INT8 粗 16 倍，
    因此舍入误差显著更大。神经网络能容忍这一点，因为单个权重精度
    不如权重矩阵的集体统计属性重要。

    提示：生产级 INT4（GPTQ、AWQ）使用校准数据来最小化输出误差，
    而非朴素的四舍五入。这将质量损失减少 2-5 倍，但需要校准数据集。
    """
    max_abs = max(abs(w) for row in weights_float for w in row)
    if max_abs == 0:
        return [[0] * len(row) for row in weights_float], 1.0
    scale = max_abs / 7.0
    quantized = [[max(-8, min(7, round(w / scale))) for w in row] for row in weights_float]
    return quantized, scale


def quantize_zeropoint_int8(
    weights_float: list[list[float]],
) -> tuple[list[list[int]], float, int]:
    """零点（非对称）量化：将 [min_W, max_W] 映射到 [0, 255]。

    与以零为中心的 absmax 不同，零点偏移使完整 8 位范围覆盖
    实际权重范围。当权重不关于零对称时更准确（在 ReLU 密集架构中常见，
    偏置会移动分布）。

    数学：scale = (w_max - w_min) / 255
          zero_point = round(-w_min / scale)
          q_i = clamp(round(w_i / scale) + zero_point, 0, 255)
    反量化：w_hat_i = (q_i - zero_point) * scale
    """
    all_weights = [w for row in weights_float for w in row]
    w_min = min(all_weights)
    w_max = max(all_weights)
    if w_max == w_min:
        return [[0] * len(row) for row in weights_float], 1.0, 0
    scale = (w_max - w_min) / 255.0
    zero_point = round(-w_min / scale)
    quantized = [
        [max(0, min(255, round(w / scale) + zero_point)) for w in row]
        for row in weights_float
    ]
    return quantized, scale, zero_point


def quantize_per_channel_int8(
    weights_float: list[list[float]],
) -> tuple[list[list[int]], list[float]]:
    """逐通道量化：每个输出行有自己的缩放因子。

    全张量量化对整个矩阵使用一个缩放因子，因此单个异常权重
    会迫使整个网格变粗。逐通道（逐行）量化让每个输出神经元
    使用自己的范围，对行幅度不均匀的矩阵大幅减少误差。

    提示：LLM.int8()（Dettmers 2022）更进一步采用混合精度分解——
    异常通道保持 fp16，其余量化为 INT8。
    """
    quantized = []
    scales = []
    for row in weights_float:
        max_abs = max(abs(w) for w in row)
        scale = max_abs / 127.0 if max_abs > 0 else 1.0
        scales.append(scale)
        quantized.append([max(-127, min(127, round(w / scale))) for w in row])
    return quantized, scales


# === 反量化函数 ===
# 反转量化映射以恢复近似浮点权重。
# 原始权重与反量化权重之间的差异就是量化误差。

def dequantize_absmax(quantized: list[list[int]], scale: float) -> list[list[float]]:
    """w_hat = q * scale。简单的乘法恢复近似浮点数。"""
    return [[q * scale for q in row] for row in quantized]


def dequantize_zeropoint(
    quantized: list[list[int]], scale: float, zero_point: int,
) -> list[list[float]]:
    """w_hat = (q - zero_point) * scale。撤销非对称偏移。"""
    return [[(q - zero_point) * scale for q in row] for row in quantized]


def dequantize_per_channel(
    quantized: list[list[int]], scales: list[float],
) -> list[list[float]]:
    """w_hat[i] = q[i] * scale[row_index]。每行使用自己的缩放因子。"""
    return [
        [q * scales[i] for q in quantized[i]]
        for i in range(len(quantized))
    ]


# === 评估辅助函数 ===

def extract_float_weights(params: dict) -> dict[str, list[list[float]]]:
    """从所有参数矩阵中提取 Value.data 为纯浮点列表。"""
    float_weights: dict[str, list[list[float]]] = {}
    for name, matrix in params.items():
        float_weights[name] = [[v.data for v in row] for row in matrix]
    return float_weights


def compute_model_size(float_weights: dict[str, list[list[float]]], bits: int) -> int:
    """计算给定位宽下的模型大小（字节）。

    Float32 = 4 字节/权重，INT8 = 1 字节/权重，INT4 = 0.5 字节/权重。
    缩放因子的额外开销可忽略不计（每个矩阵或每行一个浮点数）。
    """
    n_weights = sum(len(row) for matrix in float_weights.values() for row in matrix)
    return int(n_weights * bits / 8)


def compute_roundtrip_error(
    original: dict[str, list[list[float]]],
    dequantized: dict[str, list[list[float]]],
) -> float:
    """所有权重的最大绝对误差：max |w - dequant(quant(w))|。

    这是最坏情况的单权重误差。平均误差通常小 10-100 倍，
    但最大误差决定了是否有特定计算路径经历灾难性失真。
    """
    max_err = 0.0
    for name in original:
        for orig_row, deq_row in zip(original[name], dequantized[name]):
            for o, d in zip(orig_row, deq_row):
                max_err = max(max_err, abs(o - d))
    return max_err


def evaluate_loss(
    float_params: dict[str, list[list[float]]],
    eval_docs: list[str],
    unique_chars: list[str],
    bos: int,
) -> float:
    """使用浮点前向传播在评估文档上计算平均交叉熵损失（Loss）。"""
    total_loss = 0.0
    total_tokens = 0
    for doc in eval_docs:
        tokens = [bos] + [unique_chars.index(ch) for ch in doc] + [bos]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)
        keys: list[list[list[float]]] = [[] for _ in range(N_LAYER)]
        values: list[list[list[float]]] = [[] for _ in range(N_LAYER)]
        for pos in range(seq_len):
            logits = gpt_forward_float(tokens[pos], pos, keys, values, float_params)
            probs = softmax_float(logits)
            # 交叉熵：-log(p(target))
            p_target = max(probs[tokens[pos + 1]], 1e-10)
            total_loss += -math.log(p_target)
            total_tokens += 1
    return total_loss / total_tokens if total_tokens > 0 else float('inf')


def generate_sample(
    float_params: dict[str, list[list[float]]],
    unique_chars: list[str],
    bos: int,
    vocab_size: int,
    temperature: float = 0.5,
) -> str:
    """使用温度缩放采样从模型生成单个名字。"""
    keys: list[list[list[float]]] = [[] for _ in range(N_LAYER)]
    values: list[list[list[float]]] = [[] for _ in range(N_LAYER)]
    token_id = bos
    generated: list[str] = []
    for pos in range(BLOCK_SIZE):
        logits = gpt_forward_float(token_id, pos, keys, values, float_params)
        scaled = [l / temperature for l in logits]
        probs = softmax_float(scaled)
        token_id = random.choices(range(vocab_size), weights=probs)[0]
        if token_id == bos:
            break
        generated.append(unique_chars[token_id])
    return ''.join(generated)


# === 训练与量化 ===

if __name__ == "__main__":
    t_start = time.time()

    # === 阶段 1：训练基础模型 ===
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)

    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1

    print(f"已加载 {len(docs)} 个文档，词表：{VOCAB_SIZE} 个 Token（词元）")

    # 初始化参数
    params: dict[str, list[list[Value]]] = {}
    params['wte'] = make_matrix(VOCAB_SIZE, N_EMBD)
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)
    for li in range(N_LAYER):
        params[f'layer{li}.attn_wq'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{li}.attn_wk'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{li}.attn_wv'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{li}.attn_wo'] = make_matrix(N_EMBD, N_EMBD)
        params[f'layer{li}.mlp_fc1'] = make_matrix(4 * N_EMBD, N_EMBD)
        params[f'layer{li}.mlp_fc2'] = make_matrix(N_EMBD, 4 * N_EMBD)
    params['lm_head'] = make_matrix(VOCAB_SIZE, N_EMBD)

    param_list = [p for matrix in params.values() for row in matrix for p in row]
    print(f"参数量：{len(param_list):,}\n")

    # Adam 优化器状态
    m = [0.0] * len(param_list)
    v = [0.0] * len(param_list)

    print("正在训练基础模型...")
    for step in range(NUM_STEPS):
        doc = docs[step % len(docs)]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)

        keys: list[list[list[Value]]] = [[] for _ in range(N_LAYER)]
        values: list[list[list[Value]]] = [[] for _ in range(N_LAYER)]

        losses = []
        for pos in range(seq_len):
            logits = gpt_forward(tokens[pos], pos, keys, values, params)
            probs = softmax(logits)
            loss_t = -safe_log(probs[tokens[pos + 1]])
            losses.append(loss_t)

        loss = (1.0 / seq_len) * sum(losses)
        loss.backward()

        lr_t = LEARNING_RATE * (1 - step / NUM_STEPS)
        for i, param in enumerate(param_list):
            m[i] = BETA1 * m[i] + (1 - BETA1) * param.grad
            v[i] = BETA2 * v[i] + (1 - BETA2) * param.grad ** 2
            m_hat = m[i] / (1 - BETA1 ** (step + 1))
            v_hat = v[i] / (1 - BETA2 ** (step + 1))
            param.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            param.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{NUM_STEPS} | 损失：{loss.data:.4f}")

    t_train = time.time()
    print(f"\n训练完成（{t_train - t_start:.1f}s）。最终损失：{loss.data:.4f}")

    # === 阶段 2：提取 Float32 权重 ===
    # 从此刻起不再使用自动微分。所有操作都在纯浮点数上进行。
    # 这反映了生产级量化：你收到一个训练好的模型检查点（Checkpoint），
    # 应用训练后量化（PTQ）而无需任何额外训练。
    print("\n=== 提取 Float32 权重 ===")
    float_weights = extract_float_weights(params)

    # 使用固定评估集（前 200 个文档）进行一致的损失对比
    eval_docs = docs[:200]

    # 使用原始 float32 权重的基线损失
    baseline_loss = evaluate_loss(float_weights, eval_docs, unique_chars, BOS)
    print(f"Float32 基线损失：{baseline_loss:.4f}")

    # 重置种子以确保所有量化变体的生成可复现
    random.seed(42)
    baseline_sample = generate_sample(float_weights, unique_chars, BOS, VOCAB_SIZE)

    # === 阶段 3：INT8 量化（Absmax）===
    print("\n=== INT8 Absmax 量化 ===")
    int8_weights: dict[str, list[list[float]]] = {}
    for name, matrix in float_weights.items():
        q, s = quantize_absmax_int8(matrix)
        int8_weights[name] = dequantize_absmax(q, s)

    int8_loss = evaluate_loss(int8_weights, eval_docs, unique_chars, BOS)
    random.seed(42)
    int8_sample = generate_sample(int8_weights, unique_chars, BOS, VOCAB_SIZE)
    int8_err = compute_roundtrip_error(float_weights, int8_weights)
    print(f"INT8 absmax 损失：{int8_loss:.4f}（变化：{(int8_loss - baseline_loss) / baseline_loss * 100:+.1f}%）")

    # === 阶段 4：INT4 量化（Absmax）===
    print("\n=== INT4 Absmax 量化 ===")
    int4_weights: dict[str, list[list[float]]] = {}
    for name, matrix in float_weights.items():
        q, s = quantize_absmax_int4(matrix)
        int4_weights[name] = dequantize_absmax(q, s)

    int4_loss = evaluate_loss(int4_weights, eval_docs, unique_chars, BOS)
    random.seed(42)
    int4_sample = generate_sample(int4_weights, unique_chars, BOS, VOCAB_SIZE)
    int4_err = compute_roundtrip_error(float_weights, int4_weights)
    print(f"INT4 absmax 损失：{int4_loss:.4f}（变化：{(int4_loss - baseline_loss) / baseline_loss * 100:+.1f}%）")

    # === 阶段 5：零点量化（非对称 INT8）===
    # 当权重分布偏离零时很有用。在 ReLU 激活后或某些初始化方案下，
    # 权重可能不对称分布。零点映射捕获了这种不对称性。
    print("\n=== INT8 零点量化 ===")
    zp_weights: dict[str, list[list[float]]] = {}
    for name, matrix in float_weights.items():
        q, s, zp = quantize_zeropoint_int8(matrix)
        zp_weights[name] = dequantize_zeropoint(q, s, zp)

    zp_loss = evaluate_loss(zp_weights, eval_docs, unique_chars, BOS)
    random.seed(42)
    zp_sample = generate_sample(zp_weights, unique_chars, BOS, VOCAB_SIZE)
    zp_err = compute_roundtrip_error(float_weights, zp_weights)
    print(f"INT8 零点损失：{zp_loss:.4f}（变化：{(zp_loss - baseline_loss) / baseline_loss * 100:+.1f}%）")

    # === 阶段 6：逐通道 INT8 ===
    # 全张量量化受限于具有最大异常值的行。
    # 逐通道量化让每个输出通道有自己的缩放因子，因此
    # 单个异常行不会降低整个矩阵的精度。
    print("\n=== INT8 逐通道量化 ===")
    pc_weights: dict[str, list[list[float]]] = {}
    for name, matrix in float_weights.items():
        q, scales = quantize_per_channel_int8(matrix)
        pc_weights[name] = dequantize_per_channel(q, scales)

    pc_loss = evaluate_loss(pc_weights, eval_docs, unique_chars, BOS)
    random.seed(42)
    pc_sample = generate_sample(pc_weights, unique_chars, BOS, VOCAB_SIZE)
    pc_err = compute_roundtrip_error(float_weights, pc_weights)
    print(f"INT8 逐通道损失：{pc_loss:.4f}（变化：{(pc_loss - baseline_loss) / baseline_loss * 100:+.1f}%）")

    # === 阶段 7：对比表 ===
    t_end = time.time()

    size_32 = compute_model_size(float_weights, 32)
    size_8 = compute_model_size(float_weights, 8)
    size_4 = compute_model_size(float_weights, 4)

    print("\n" + "=" * 80)
    print("=== 量化结果 ===")
    print("=" * 80)

    header = f"{'Method':<24} {'Bits':>4} {'Size':>9} {'Loss':>8} {'Delta':>8} {'Max Err':>10} {'Sample':<14}"
    print(header)
    print("-" * len(header))

    rows = [
        ("Float32 (baseline)", 32, size_32, baseline_loss, 0.0, 0.0, baseline_sample),
        ("INT8 absmax", 8, size_8, int8_loss,
         (int8_loss - baseline_loss) / baseline_loss * 100, int8_err, int8_sample),
        ("INT8 per-channel", 8, size_8, pc_loss,
         (pc_loss - baseline_loss) / baseline_loss * 100, pc_err, pc_sample),
        ("INT8 zero-point", 8, size_8, zp_loss,
         (zp_loss - baseline_loss) / baseline_loss * 100, zp_err, zp_sample),
        ("INT4 absmax", 4, size_4, int4_loss,
         (int4_loss - baseline_loss) / baseline_loss * 100, int4_err, int4_sample),
    ]

    for name, bits, size, loss_val, delta, err, sample in rows:
        delta_str = "---" if delta == 0.0 else f"{delta:+.1f}%"
        err_str = "---" if err == 0.0 else f"{err:.6f}"
        # 截断样本以便显示
        sample_disp = sample[:12] if len(sample) > 12 else sample
        print(f"{name:<24} {bits:>4} {size:>7,} B {loss_val:>8.4f} {delta_str:>8} {err_str:>10} {sample_disp:<14}")

    print(f"\n压缩比：float32->INT8 = {size_32 / size_8:.1f}x，"
          f"float32->INT4 = {size_32 / size_4:.1f}x")

    # 突出关键发现：逐通道优于全张量
    if pc_loss < int8_loss:
        print("逐通道 INT8 优于全张量 INT8（损失变化更小）。")
    else:
        print("全张量和逐通道 INT8 在此小模型上表现相当。")

    # === 量化为何有效 ===
    # 神经网络对权重精度损失的鲁棒性有两个原因：
    # 1. 冗余性：数千个权重对每个输出做出贡献，因此单个
    #    舍入误差会被平均掉。这是中心极限定理的体现。
    # 2. 权重分布近似高斯且方差较小。大多数权重接近零，
    #    而量化网格在零附近最密集。只有异常权重才会遭受显著的舍入误差。
    #
    # INT8 保留约 99% 的信息（256 个量化级别）。
    # INT4 是实际极限——16 个级别会导致明显退化。
    # INT2（4 个级别）通常会完全破坏模型质量。
    #
    # 提示：生产级量化添加了本脚本省略的几种复杂方法：
    # - GPTQ/AWQ 使用校准数据最小化层间输出重建误差
    # - 混合精度将敏感层（首/尾层）保持在更高精度
    # - 激活量化（不仅是权重）用于完全整数推理
    # - 分组量化：逐通道但每组 32-128 个元素共享一个缩放因子
    # - SmoothQuant 将量化难度从激活转移到权重

    print(f"\n总运行时间：{t_end - t_start:.1f}s")
