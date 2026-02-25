"""
为什么自回归生成在每一步都会重复计算冗余工作，以及 KV 缓存（KV-Cache）如何通过
在序列间记忆键/值投影来消除这种冗余。
"""
# 参考文献：Pope 等人，"Efficiently Scaling Transformer Inference"（2022），KV 缓存
# 分析。Kwon 等人，"Efficient Memory Management for Large Language Model Serving
# with PagedAttention"（2023），分页分配。架构遵循 microgpt 模式
#（Radford 等人，2019），带有教学简化。

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)


# === 常量与超参数 ===

# 模型架构——用于演示缓存机制的最小可行 Transformer。
# 模型只需产生非随机输出即可；生成质量是次要的。
N_EMBD = 16
N_HEAD = 2
N_LAYER = 1
BLOCK_SIZE = 32
HEAD_DIM = N_EMBD // N_HEAD  # 8

# 训练（Training）
LEARNING_RATE = 0.01
BETA1 = 0.85
BETA2 = 0.99
EPS_ADAM = 1e-8
NUM_STEPS = 300

# 推理（Inference）对比
GEN_LEN = 16  # 用于对比的生成字符数
PAGE_BLOCK_SIZE = 4  # 分页注意力模拟中每个块的位置数

# 数据
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 提示：生产级 KV 缓存在数十层中存储数千个位置，头维度为 128。
# 我们的小维度（1 层、8 维头）保留了算法结构，同时将运行时间控制在一分钟内。


# === 数据加载 ===

def load_data(url: str, filename: str) -> list[str]:
    """下载并解析训练语料。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)
    with open(filename, "r") as f:
        return [line.strip() for line in f if line.strip()]


# === 标量自动微分引擎（紧凑版）===
# 仅用于训练（Training）。训练完成后，我们将权重（Weight）提取为纯浮点数，
# 用原始算术运行推理（Inference）——将 KV 缓存对比与自动微分开销隔离，
# 并使乘法计数精确。

class Value:
    """带反向模式自动微分的标量。参见 docs/autograd-interface.md 获取规范。"""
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

    def exp(self) -> Value:
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def relu(self) -> Value:
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def backward(self) -> None:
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
            for child, lg in zip(v._children, v._local_grads):
                child.grad += lg * v.grad


# --- 本脚本中的自动微分 ---
# 紧凑的 Value 类仅用于训练小模型。推理对比操作提取的纯浮点数，
# 以便在无自动微分开销的情况下计数乘法次数。
# 参见 docs/autograd-interface.md 获取规范接口。


# === 训练辅助函数（基于 Value）===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]

def linear_v(x: list[Value], w: list[list[Value]]) -> list[Value]:
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]

def softmax_v(logits: list[Value]) -> list[Value]:
    mx = max(v.data for v in logits)
    exps = [(v - mx).exp() for v in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm_v(x: list[Value]) -> list[Value]:
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def safe_log(prob: Value) -> Value:
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


def gpt_forward_train(
    token_id: int, pos_id: int,
    keys: list[list[list[Value]]], values: list[list[list[Value]]],
    params: dict[str, list[list[Value]]],
) -> list[Value]:
    """训练用的单 Token（词元）前向传播（基于 Value）。"""
    x = [t + p for t, p in zip(params['wte'][token_id], params['wpe'][pos_id])]
    x = rmsnorm_v(x)
    for li in range(N_LAYER):
        x_res = x
        x = rmsnorm_v(x)
        q = linear_v(x, params[f'l{li}.wq'])
        k = linear_v(x, params[f'l{li}.wk'])
        v = linear_v(x, params[f'l{li}.wv'])
        keys[li].append(k)
        values[li].append(v)
        x_attn: list[Value] = []
        for h in range(N_HEAD):
            hs = h * HEAD_DIM
            q_h = q[hs:hs + HEAD_DIM]
            k_h = [kt[hs:hs + HEAD_DIM] for kt in keys[li]]
            v_h = [vt[hs:hs + HEAD_DIM] for vt in values[li]]
            scores = [sum(q_h[j] * k_h[t][j] for j in range(HEAD_DIM)) / (HEAD_DIM ** 0.5)
                      for t in range(len(k_h))]
            weights = softmax_v(scores)
            x_attn.extend([sum(weights[t] * v_h[t][j] for t in range(len(v_h)))
                           for j in range(HEAD_DIM)])
        x = linear_v(x_attn, params[f'l{li}.wo'])
        x = [a + b for a, b in zip(x, x_res)]
        x_res = x
        x = rmsnorm_v(x)
        x = linear_v(x, params[f'l{li}.fc1'])
        x = [xi.relu() for xi in x]
        x = linear_v(x, params[f'l{li}.fc2'])
        x = [a + b for a, b in zip(x, x_res)]
    return linear_v(x, params['lm_head'])


# === 纯浮点推理辅助函数 ===
# 训练后，将 Value.data 提取为嵌套的纯浮点列表。
# 以下所有推理对比函数均操作浮点数并计数乘法次数。

def extract(w: list[list[Value]]) -> list[list[float]]:
    """剥离自动微分包装：list[list[Value]] -> list[list[float]]。"""
    return [[v.data for v in row] for row in w]


def linear_f(x: list[float], w: list[list[float]], counter: list[int]) -> list[float]:
    """纯浮点矩阵-向量乘法。计数每次标量乘法。"""
    counter[0] += len(w) * len(x)
    return [sum(w[i][j] * x[j] for j in range(len(x))) for i in range(len(w))]


def softmax_f(logits: list[float]) -> list[float]:
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]


def rmsnorm_f(x: list[float]) -> list[float]:
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]


# === 无 KV 缓存的推理 ===
# 每个生成步骤从头重新计算所有位置的 Q/K/V 投影。
# 这是如果我们将每一步视为独立的注意力工作方式：输入整个序列，
# 关注所有内容，丢弃中间状态，重复。
# T 步的总工作量：sum(t * C_proj + t^2 * C_attn for t in 1..T) ~ O(T^3)

def generate_no_cache(
    prompt_tok: int, wf: dict[str, list[list[float]]],
    vocab_size: int, gen_len: int,
) -> tuple[list[int], list[int]]:
    """无 KV 缓存的 Token（词元）生成。返回 (tokens, muls_per_step)。"""
    tokens = [prompt_tok]
    muls_per_step: list[int] = []

    for step in range(gen_len):
        counter = [0]
        seq = tokens  # 每一步从头重新处理整个序列
        seq_len = len(seq)

        # 嵌入（Embedding）所有位置
        embeddings: list[list[float]] = []
        for pos, tid in enumerate(seq):
            x = [wf['wte'][tid][j] + wf['wpe'][pos][j] for j in range(N_EMBD)]
            embeddings.append(rmsnorm_f(x))

        # Transformer 层——对每个位置重新计算 Q、K、V
        hiddens = [row[:] for row in embeddings]
        for li in range(N_LAYER):
            residuals = [row[:] for row in hiddens]
            normed = [rmsnorm_f(h) for h in hiddens]

            # 将所有位置投影到 Q、K、V——这就是冗余工作。
            # 位置 0..(t-1) 在前面的步骤中已经投影过了。
            all_q = [linear_f(normed[p], wf[f'l{li}.wq'], counter) for p in range(seq_len)]
            all_k = [linear_f(normed[p], wf[f'l{li}.wk'], counter) for p in range(seq_len)]
            all_v = [linear_f(normed[p], wf[f'l{li}.wv'], counter) for p in range(seq_len)]

            # 在完整序列上进行因果多头注意力
            attn_out: list[list[float]] = []
            for pos in range(seq_len):
                head_cat: list[float] = []
                for h in range(N_HEAD):
                    hs = h * HEAD_DIM
                    q_h = all_q[pos][hs:hs + HEAD_DIM]
                    # 因果：只关注位置 0..pos
                    scores: list[float] = []
                    for t in range(pos + 1):
                        k_h = all_k[t][hs:hs + HEAD_DIM]
                        dot = sum(q_h[j] * k_h[j] for j in range(HEAD_DIM))
                        counter[0] += HEAD_DIM
                        scores.append(dot / (HEAD_DIM ** 0.5))
                    weights = softmax_f(scores)
                    for j in range(HEAD_DIM):
                        val = 0.0
                        for t in range(pos + 1):
                            val += weights[t] * all_v[t][hs + j]
                            counter[0] += 1
                        head_cat.append(val)
                attn_out.append(head_cat)

            # 输出投影 + 残差连接（Residual Connection）
            for pos in range(seq_len):
                projected = linear_f(attn_out[pos], wf[f'l{li}.wo'], counter)
                hiddens[pos] = [a + b for a, b in zip(projected, residuals[pos])]

            # MLP + 残差连接
            for pos in range(seq_len):
                res2 = hiddens[pos][:]
                h = rmsnorm_f(hiddens[pos])
                h = linear_f(h, wf[f'l{li}.fc1'], counter)
                h = [max(0.0, v) for v in h]
                h = linear_f(h, wf[f'l{li}.fc2'], counter)
                hiddens[pos] = [a + b for a, b in zip(h, res2)]

        # 仅从最后位置获取 logits
        logits = linear_f(hiddens[-1], wf['lm_head'], counter)
        probs = softmax_f(logits)
        next_tok = max(range(vocab_size), key=lambda i: probs[i])
        tokens.append(next_tok)
        muls_per_step.append(counter[0])

    return tokens[1:], muls_per_step


# === 使用 KV 缓存的推理 ===
# 每一步仅为新 Token（词元）计算 Q/K/V。将 K 和 V 追加到缓存中。
# 注意力：Q_new 关注所有缓存的 K (0..t)、V (0..t)。
# 每步工作量：C_proj + t * C_attn ~ O(t)。T 步总量：O(T^2)——比无缓存低一个数量级。
# 洞察：在自回归解码中，过去 Token 的 K 和 V 投影永远不会改变。
# 重新计算它们是纯粹的浪费——KV 缓存是线性投影的记忆化。

def generate_with_cache(
    prompt_tok: int, wf: dict[str, list[list[float]]],
    vocab_size: int, gen_len: int,
) -> tuple[list[int], list[int], list[int]]:
    """使用 KV 缓存的 Token（词元）生成。返回 (tokens, muls_per_step, cache_sizes)。"""
    tokens: list[int] = []
    muls_per_step: list[int] = []
    cache_sizes: list[int] = []

    # KV 缓存：存储每层每个位置的已投影 K 和 V 向量。
    # 形状：kv_cache[layer] = {'k': 向量列表, 'v': 向量列表}
    kv_cache: list[dict[str, list[list[float]]]] = [
        {'k': [], 'v': []} for _ in range(N_LAYER)
    ]

    current_tok = prompt_tok
    for step in range(gen_len):
        counter = [0]
        pos = step

        # 仅嵌入新 Token（词元）——先前的嵌入无需重新计算
        x = [wf['wte'][current_tok][j] + wf['wpe'][pos][j] for j in range(N_EMBD)]
        x = rmsnorm_f(x)

        for li in range(N_LAYER):
            x_res = x[:]
            x = rmsnorm_f(x)

            # 仅投影新 Token——这就是缓存节省工作量的地方。
            # 无缓存：投影所有 t 个 Token。有缓存：投影 1 个 Token。
            q = linear_f(x, wf[f'l{li}.wq'], counter)
            k = linear_f(x, wf[f'l{li}.wk'], counter)
            v = linear_f(x, wf[f'l{li}.wv'], counter)

            # 将新 K、V 追加到缓存（缓存每步增长一个条目）
            kv_cache[li]['k'].append(k)
            kv_cache[li]['v'].append(v)

            # 注意力：新 Token 的 Q 关注所有缓存的 K/V
            head_cat: list[float] = []
            cached_len = len(kv_cache[li]['k'])
            for h in range(N_HEAD):
                hs = h * HEAD_DIM
                q_h = q[hs:hs + HEAD_DIM]
                scores: list[float] = []
                for t in range(cached_len):
                    k_h = kv_cache[li]['k'][t][hs:hs + HEAD_DIM]
                    dot = sum(q_h[j] * k_h[j] for j in range(HEAD_DIM))
                    counter[0] += HEAD_DIM
                    scores.append(dot / (HEAD_DIM ** 0.5))
                weights = softmax_f(scores)
                for j in range(HEAD_DIM):
                    val = 0.0
                    for t in range(cached_len):
                        val += weights[t] * kv_cache[li]['v'][t][hs + j]
                        counter[0] += 1
                    head_cat.append(val)

            x = linear_f(head_cat, wf[f'l{li}.wo'], counter)
            x = [a + b for a, b in zip(x, x_res)]
            x_res = x[:]
            x = rmsnorm_f(x)
            x = linear_f(x, wf[f'l{li}.fc1'], counter)
            x = [max(0.0, v) for v in x]
            x = linear_f(x, wf[f'l{li}.fc2'], counter)
            x = [a + b for a, b in zip(x, x_res)]

        logits = linear_f(x, wf['lm_head'], counter)
        probs = softmax_f(logits)
        next_tok = max(range(vocab_size), key=lambda i: probs[i])
        tokens.append(next_tok)
        current_tok = next_tok
        muls_per_step.append(counter[0])

        # 缓存内存：每个缓存位置 2 (K+V) * n_layer * n_embd 个浮点数
        total_cached_floats = 2 * N_LAYER * N_EMBD * len(kv_cache[0]['k'])
        cache_sizes.append(total_cached_floats)

    return tokens, muls_per_step, cache_sizes


# === PagedAttention（分页注意力）模拟 ===
# 生产系统（vLLM）无法为每个序列的 KV 缓存预分配连续内存，因为序列长度
# 未知且可变。PagedAttention 借鉴了操作系统虚拟内存的思想：按需分配固定大小的块，
# 通过页表将逻辑位置映射到物理块。这消除了过度分配导致的碎片化，
# 并允许跨序列共享物理块（例如共享前缀）。

def simulate_paged_attention(seq_len: int, block_size: int) -> None:
    """演示 PagedAttention（分页注意力）如何分配和映射缓存块。"""
    print(f"\n=== PagedAttention（分页注意力）模拟 ===")
    print(f"块大小：{block_size} 个位置 | 序列长度：{seq_len}")
    print(f"每个块容纳 {block_size} 个位置的 KV 数据\n")

    # 页表：将逻辑块索引映射到物理块索引
    # 物理块按需从池中分配
    page_table: list[int] = []
    next_physical_block = 0

    print("分配跟踪：")
    for pos in range(seq_len):
        logical_block = pos // block_size
        slot_in_block = pos % block_size

        # 进入新逻辑块时分配新物理块
        if logical_block >= len(page_table):
            page_table.append(next_physical_block)
            print(f"  位置 {pos:>2}：需要新块 -> "
                  f"逻辑块 {logical_block} -> 物理块 {next_physical_block}")
            next_physical_block += 1
        else:
            print(f"  位置 {pos:>2}：逻辑块 {logical_block} 的槽位 {slot_in_block}"
                  f"（物理块 {page_table[logical_block]}）")

    print(f"\n页表（逻辑 -> 物理）：")
    for i, phys in enumerate(page_table):
        start = i * block_size
        end = min(start + block_size - 1, seq_len - 1)
        status = "已满" if (i + 1) * block_size <= seq_len else f"{seq_len - i * block_size}/{block_size}"
        print(f"  逻辑块 {i} -> 物理块 {phys} "
              f"[位置 {start}-{end}] {status}")

    # 提示：在生产中，物理块在序列间共享。两个以相同系统消息开头的提示
    # 复用共享前缀的相同物理块——vLLM 的写时复制避免了 KV 数据的重复。
    # 我们模拟单序列分配；多序列共享才是大规模下真正的内存节省。
    wasted = len(page_table) * block_size - seq_len
    print(f"\n已分配块数：{len(page_table)}（{len(page_table) * block_size} 个槽位）")
    print(f"已使用槽位：{seq_len} | 浪费：{wasted}"
          f"（{100 * wasted / (len(page_table) * block_size):.0f}% 内部碎片）")


# === 主程序 ===

if __name__ == "__main__":
    # -- 加载数据并构建词表 --
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)
    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1
    print(f"已加载 {len(docs)} 个文档，词表大小：{VOCAB_SIZE}")

    # -- 训练小模型 --
    # 训练不是重点——我们只需要一个产生确定性、非随机输出的模型，
    # 使有缓存和无缓存的对比有意义。
    print(f"\n正在训练小模型（{NUM_STEPS} 步）...")
    params: dict[str, list[list[Value]]] = {}
    params['wte'] = make_matrix(VOCAB_SIZE, N_EMBD)
    params['wpe'] = make_matrix(BLOCK_SIZE, N_EMBD)
    for li in range(N_LAYER):
        params[f'l{li}.wq'] = make_matrix(N_EMBD, N_EMBD)
        params[f'l{li}.wk'] = make_matrix(N_EMBD, N_EMBD)
        params[f'l{li}.wv'] = make_matrix(N_EMBD, N_EMBD)
        params[f'l{li}.wo'] = make_matrix(N_EMBD, N_EMBD)
        params[f'l{li}.fc1'] = make_matrix(4 * N_EMBD, N_EMBD)
        params[f'l{li}.fc2'] = make_matrix(N_EMBD, 4 * N_EMBD)
    params['lm_head'] = make_matrix(VOCAB_SIZE, N_EMBD)

    param_list = [p for w in params.values() for row in w for p in row]
    m_state = [0.0] * len(param_list)
    v_state = [0.0] * len(param_list)

    for step in range(NUM_STEPS):
        doc = docs[step % len(docs)]
        tokens = [BOS] + [unique_chars.index(ch) for ch in doc] + [BOS]
        seq_len = min(BLOCK_SIZE, len(tokens) - 1)
        keys_t = [[] for _ in range(N_LAYER)]
        vals_t = [[] for _ in range(N_LAYER)]
        losses: list[Value] = []
        for pos in range(seq_len):
            logits = gpt_forward_train(tokens[pos], pos, keys_t, vals_t, params)
            probs = softmax_v(logits)
            losses.append(-safe_log(probs[tokens[pos + 1]]))
        loss = (1.0 / seq_len) * sum(losses)
        loss.backward()

        lr_t = LEARNING_RATE * (1 - step / NUM_STEPS)
        for i, p in enumerate(param_list):
            m_state[i] = BETA1 * m_state[i] + (1 - BETA1) * p.grad
            v_state[i] = BETA2 * v_state[i] + (1 - BETA2) * p.grad ** 2
            m_hat = m_state[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_state[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{NUM_STEPS} | 损失：{loss.data:.4f}")

    print(f"训练完成。最终损失：{loss.data:.4f}")

    # -- 将权重提取为纯浮点数 --
    wf: dict[str, list[list[float]]] = {k: extract(v) for k, v in params.items()}

    # -- 用相同的提示运行两种推理方法 --
    prompt_tok = BOS
    print(f"\n=== KV 缓存（KV-Cache）对比 ===")
    print(f"从 BOS Token 生成 {GEN_LEN} 个字符的序列\n")

    t0 = time.time()
    toks_no_cache, muls_no = generate_no_cache(prompt_tok, wf, VOCAB_SIZE, GEN_LEN)
    time_no = time.time() - t0

    t0 = time.time()
    toks_cached, muls_yes, cache_sizes = generate_with_cache(prompt_tok, wf, VOCAB_SIZE, GEN_LEN)
    time_cached = time.time() - t0

    # -- 验证输出完全相同 --
    # 两种方法计算完全相同的数学函数。KV 缓存是计算捷径，
    # 不是近似——输出必须完全匹配。
    assert toks_no_cache == toks_cached, (
        f"输出不匹配：无缓存产生 {toks_no_cache}，有缓存产生 {toks_cached}"
    )

    # -- 打印逐步对比 --
    name_no = [unique_chars[t] if t != BOS else '.' for t in toks_no_cache]
    name_yes = [unique_chars[t] if t != BOS else '.' for t in toks_cached]

    header = f"{'Step':>4}  {'No Cache (muls)':>16}  {'With Cache (muls)':>18}  {'Speedup':>8}  {'Match':>5}"
    print(header)
    print("-" * len(header))
    for i in range(GEN_LEN):
        ratio = muls_no[i] / muls_yes[i] if muls_yes[i] > 0 else 0
        match = "yes" if toks_no_cache[i] == toks_cached[i] else "NO"
        print(f"{i + 1:>4}  {muls_no[i]:>16,}  {muls_yes[i]:>18,}  {ratio:>7.1f}x  {match:>5}")

    total_no = sum(muls_no)
    total_yes = sum(muls_yes)
    overall_ratio = total_no / total_yes if total_yes > 0 else 0
    print(f"\n总乘法次数 -- 无缓存：{total_no:,} | 有缓存：{total_yes:,} | "
          f"比率：{overall_ratio:.1f}x")
    print(f"运行时间 -- 无缓存：{time_no:.3f}s | 有缓存：{time_cached:.3f}s")

    generated_str = ''.join(name_yes)
    print(f"\n生成结果：\"{generated_str}\"（两种方法完全相同）")

    # -- 内存增长分析 --
    # KV 缓存每层每位置存储 2 个向量（K 和 V），每个大小为 n_embd。
    # 内存增长严格线性于序列长度——无二次增长。
    # 这种线性增长就是为什么长上下文模型（100K+ Token）受内存限制：
    # 在 d_model=4096、40 层、100K Token 时，缓存在 float16 下约 32GB。
    floats_per_pos = 2 * N_LAYER * N_EMBD
    print(f"\n=== 内存增长 ===")
    print(f"{'Position':>8}   {'Cache Size (floats)':>20}   {'Cache Size (bytes, float32)':>28}")
    print("-" * 62)
    for i in range(GEN_LEN):
        n_floats = cache_sizes[i]
        n_bytes = n_floats * 4
        print(f"{i + 1:>8}   {n_floats:>20,}   {n_bytes:>28,}")

    print(f"\n增长：线性 O(n) —— 每位置 {floats_per_pos} 个浮点数"
          f"（2 * {N_LAYER} 层 * {N_EMBD} 嵌入维度）")
    print(f"提示：LLaMA-2 70B 有 80 层、8192 嵌入维度、4K 上下文 = "
          f"float16 下约 5.2 GB KV 缓存。")
    print(f"这就是为什么 KV 缓存内存（而非计算）是长序列的瓶颈。")

    # -- 分页注意力 --
    simulate_paged_attention(GEN_LEN, PAGE_BLOCK_SIZE)
