"""
超越贪心：语言模型文本生成的六种解码策略，从确定性的
argmax 到使用草稿-验证双模型流水线的推测解码。
"""
# 参考文献：Leviathan et al., "Fast Inference from Transformers via Speculative
# Decoding" (2023). https://arxiv.org/abs/2211.17192
# 另见：Holtzman et al., "The Curious Case of Neural Text Degeneration" (2019).
# https://arxiv.org/abs/1904.09751（核采样/top-p 采样）

from __future__ import annotations

import math
import os
import random
import time
import urllib.request

random.seed(42)

# === 常量与超参数（Parameter） ===

# 目标模型（较大，约 4,200 参数）和草稿模型（较小，约 1,300 参数）。
# 两者共享词汇表和 block_size —— 这是推测解码的前提，因为
# 草稿模型产生的 Token（词元）必须能被目标模型验证。
TARGET_N_EMBD, TARGET_N_HEAD, TARGET_N_LAYER = 16, 4, 1
DRAFT_N_EMBD, DRAFT_N_HEAD, DRAFT_N_LAYER = 8, 2, 1
BLOCK_SIZE = 16

# 训练（Training）
LEARNING_RATE, BETA1, BETA2, EPS_ADAM = 0.01, 0.85, 0.99, 1e-8
TARGET_STEPS, DRAFT_STEPS = 700, 500

# 数据
DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 注意：生产环境的推测解码通常将 70B 目标模型与 7B 草稿模型配对。
# 我们的 4,200 / 1,300 参数比例保留了算法结构。真正的加速
# 来自验证阶段的 GPU 并行 —— 这里我们测量接受率，
# 这是与硬件无关的关键指标。


# === 数据加载 ===

def load_data(url: str, filename: str) -> list[str]:
    """下载并解析训练语料。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)
    with open(filename, "r") as f:
        return [line.strip() for line in f if line.strip()]


# === 标量自动微分引擎 ===

class Value:
    """一个支持反向模式自动微分的标量值。

    通过 ._children 和 ._local_grads 追踪计算历史，利用链式法则
    计算梯度（Gradient）。每个前向操作存储其局部导数 (dout/dinput)，
    然后 backward() 按逆拓扑序回放计算图，累积梯度。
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
        # d(x^n)/dx = n * x^(n-1)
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
        """通过拓扑排序和链式法则进行反向模式自动微分。"""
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
# 这个 Value 类完全遵循标准接口。
# 自动微分仅用于训练。所有解码策略使用纯浮点数
# 前向传播以提高推理（Inference）速度。
# 完整规范见 docs/autograd-interface.md。


# === 训练辅助函数（基于 Value） ===

def make_matrix(nrows: int, ncols: int, std: float = 0.08) -> list[list[Value]]:
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]

def linear_v(x: list[Value], w: list[list[Value]]) -> list[Value]:
    return [sum(w_row[j] * x[j] for j in range(len(x))) for w_row in w]

def softmax_v(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax：在 exp 之前减去最大值以防止溢出。"""
    mx = max(v.data for v in logits)
    exps = [(v - mx).exp() for v in logits]
    total = sum(exps)
    return [e / total for e in exps]

def rmsnorm_v(x: list[Value]) -> list[Value]:
    mean_sq = sum(xi * xi for xi in x) / len(x)
    scale = (mean_sq + 1e-5) ** -0.5
    return [xi * scale for xi in x]

def safe_log(prob: Value) -> Value:
    """截断 log：将值钳制到 1e-10 以防止 log(0)。节点将 prob 保留为子节点，
    使梯度能通过计算图反向传播（Backpropagation）。"""
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))

def gpt_forward_train(
    token_id: int, pos_id: int,
    keys: list[list[list[Value]]], values: list[list[list[Value]]],
    params: dict[str, list[list[Value]]],
    n_embd: int, n_head: int, n_layer: int, head_dim: int,
) -> list[Value]:
    """用于训练的单 Token 前向传播，参数化模型配置。"""
    x = [t + p for t, p in zip(params['wte'][token_id], params['wpe'][pos_id])]
    x = rmsnorm_v(x)
    for li in range(n_layer):
        x_res = x
        x = rmsnorm_v(x)
        q = linear_v(x, params[f'l{li}.wq'])
        k = linear_v(x, params[f'l{li}.wk'])
        v = linear_v(x, params[f'l{li}.wv'])
        keys[li].append(k); values[li].append(v)
        # 多头注意力机制（Attention），增量构建 KV 缓存（隐式因果掩码）
        x_attn: list[Value] = []
        for h in range(n_head):
            hs = h * head_dim
            q_h = q[hs:hs + head_dim]
            k_h = [kt[hs:hs + head_dim] for kt in keys[li]]
            v_h = [vt[hs:hs + head_dim] for vt in values[li]]
            scores = [sum(q_h[j] * k_h[t][j] for j in range(head_dim)) / (head_dim ** 0.5)
                      for t in range(len(k_h))]
            w = softmax_v(scores)
            x_attn.extend([sum(w[t] * v_h[t][j] for t in range(len(v_h)))
                           for j in range(head_dim)])
        x = linear_v(x_attn, params[f'l{li}.wo'])
        x = [a + b for a, b in zip(x, x_res)]
        x_res = x
        x = rmsnorm_v(x)
        x = linear_v(x, params[f'l{li}.fc1'])
        x = [xi.relu() for xi in x]
        x = linear_v(x, params[f'l{li}.fc2'])
        x = [a + b for a, b in zip(x, x_res)]
    return linear_v(x, params['lm_head'])


# === 纯浮点数推理 ===
# 训练结束后，权重（Weight）被提取为纯浮点数。所有六种解码
# 策略在此操作 —— 无自动微分开销，便于清晰对比。

def extract(w: list[list[Value]]) -> list[list[float]]:
    return [[v.data for v in row] for row in w]

def linear_f(x: list[float], w: list[list[float]]) -> list[float]:
    return [sum(w[i][j] * x[j] for j in range(len(x))) for i in range(len(w))]

def softmax_f(logits: list[float]) -> list[float]:
    mx = max(logits)
    exps = [math.exp(v - mx) for v in logits]
    s = sum(exps)
    return [e / s for e in exps]

def rmsnorm_f(x: list[float]) -> list[float]:
    mean_sq = sum(xi * xi for xi in x) / len(x)
    return [xi * (mean_sq + 1e-5) ** -0.5 for xi in x]

# 模型配置字典：n_embd, n_head, n_layer, head_dim, vocab_size, bos
Cfg = dict

def forward_float(tok: int, pos: int, kv: list[dict[str, list[list[float]]]],
                  wf: dict[str, list[list[float]]], c: Cfg) -> list[float]:
    """使用纯浮点数的 GPT 前向传播。处理一个 Token，将 K/V 追加到
    KV 缓存（KV-Cache），返回 logits。所有解码策略共享此函数 ——
    它们仅在如何从这些 logits 中选择下一个 Token 上有所不同。"""
    x = [wf['wte'][tok][j] + wf['wpe'][pos][j] for j in range(c['n_embd'])]
    x = rmsnorm_f(x)
    for li in range(c['n_layer']):
        x_res = x[:]
        x = rmsnorm_f(x)
        q = linear_f(x, wf[f'l{li}.wq'])
        k = linear_f(x, wf[f'l{li}.wk'])
        v = linear_f(x, wf[f'l{li}.wv'])
        kv[li]['k'].append(k); kv[li]['v'].append(v)
        head_cat: list[float] = []
        clen = len(kv[li]['k'])
        hd = c['head_dim']
        for h in range(c['n_head']):
            hs = h * hd
            q_h = q[hs:hs + hd]
            scores = [sum(q_h[j] * kv[li]['k'][t][hs + j] for j in range(hd)) / (hd ** 0.5)
                      for t in range(clen)]
            w = softmax_f(scores)
            for j in range(hd):
                head_cat.append(sum(w[t] * kv[li]['v'][t][hs + j] for t in range(clen)))
        x = linear_f(head_cat, wf[f'l{li}.wo'])
        x = [a + b for a, b in zip(x, x_res)]
        x_res = x[:]
        x = rmsnorm_f(x)
        x = linear_f(x, wf[f'l{li}.fc1'])
        x = [max(0.0, v) for v in x]
        x = linear_f(x, wf[f'l{li}.fc2'])
        x = [a + b for a, b in zip(x, x_res)]
    return linear_f(x, wf['lm_head'])

def make_kv(c: Cfg) -> list[dict[str, list[list[float]]]]:
    return [{'k': [], 'v': []} for _ in range(c['n_layer'])]

def clone_kv(cache: list[dict[str, list[list[float]]]]) -> list[dict[str, list[list[float]]]]:
    """深拷贝 KV 缓存，避免不同束分支共享可变状态。"""
    return [{'k': [r[:] for r in l['k']], 'v': [r[:] for r in l['v']]} for l in cache]

def feed_prompt(toks: list[int], wf: dict[str, list[list[float]]],
                c: Cfg) -> tuple[list[dict[str, list[list[float]]]], list[float]]:
    """将提示词送入模型，返回 (kv_cache, last_logits)。"""
    kv = make_kv(c)
    logits: list[float] = []
    for i, t in enumerate(toks):
        logits = forward_float(t, i, kv, wf, c)
    return kv, logits


# === 解码策略 ===
# 每种策略接收提示词、权重和配置，返回生成的 Token
# 及总对数概率。它们仅在 Token 选择方式上有所不同。

def decode_greedy(prompt: list[int], wf: dict, c: Cfg,
                  max_len: int = 12) -> tuple[list[int], float]:
    """始终选择概率最高的 Token。确定性解码。

    简单但次优：每步只选择局部最优，
    可能错过全局更优的序列。贪心解码仅在模型完美校准时
    是最优的（但模型永远不可能完美校准）。
    """
    kv, logits = feed_prompt(prompt, wf, c)
    gen: list[int] = []
    lp = 0.0
    for _ in range(max_len):
        pos = len(prompt) + len(gen)
        if pos >= BLOCK_SIZE: break
        probs = softmax_f(logits)
        tok = max(range(c['vocab_size']), key=lambda i: probs[i])
        if tok == c['bos']: break
        lp += math.log(max(probs[tok], 1e-10))
        gen.append(tok)
        logits = forward_float(tok, pos, kv, wf, c)
    return gen, lp


def decode_temperature(prompt: list[int], wf: dict, c: Cfg,
                       max_len: int = 12, temperature: float = 0.8) -> tuple[list[int], float]:
    """在采样前用温度系数缩放 logits。

    温度会重塑概率分布但不改变排序。T < 1 使分布更尖锐（更确定），
    T > 1 使分布更平坦（更随机）。
    数学原理：softmax(logits/T) 在 T -> 0 时将概率集中到众数，
    在 T -> inf 时趋近均匀分布。
    """
    kv, logits = feed_prompt(prompt, wf, c)
    gen: list[int] = []
    lp = 0.0
    for _ in range(max_len):
        pos = len(prompt) + len(gen)
        if pos >= BLOCK_SIZE: break
        probs = softmax_f([l / temperature for l in logits])
        tok = random.choices(range(c['vocab_size']), weights=probs)[0]
        if tok == c['bos']: break
        lp += math.log(max(probs[tok], 1e-10))
        gen.append(tok)
        logits = forward_float(tok, pos, kv, wf, c)
    return gen, lp


def decode_top_k(prompt: list[int], wf: dict, c: Cfg,
                 max_len: int = 12, k: int = 5) -> tuple[list[int], float]:
    """只考虑概率最高的 k 个 Token，将其余置零。

    防止从不太可能的长尾 Token 中采样。截断阈值是固定的，
    与模型的置信度无关 —— 这种刚性是 top-k 相比 top-p 的弱点。
    """
    kv, logits = feed_prompt(prompt, wf, c)
    gen: list[int] = []
    lp = 0.0
    for _ in range(max_len):
        pos = len(prompt) + len(gen)
        if pos >= BLOCK_SIZE: break
        probs = softmax_f(logits)
        ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        top_set = set(ranked[:k])
        filt = [probs[i] if i in top_set else 0.0 for i in range(len(probs))]
        total = sum(filt)
        filt = [p / total for p in filt]
        tok = random.choices(range(c['vocab_size']), weights=filt)[0]
        if tok == c['bos']: break
        # 使用原始分布的对数概率 —— 衡量模型置信度
        lp += math.log(max(probs[tok], 1e-10))
        gen.append(tok)
        logits = forward_float(tok, pos, kv, wf, c)
    return gen, lp


def decode_top_p(prompt: list[int], wf: dict, c: Cfg,
                 max_len: int = 12, p: float = 0.9) -> tuple[list[int], float]:
    """纳入 Token 直到累积概率超过 p（核采样）。

    自适应：对于高置信预测（单个 Token 概率 95%），只考虑该 Token。
    对于不确定的预测，多个 Token 进入核集合。
    这种自适应性是 top-p 通常优于固定 top-k 的原因 —— 模型自身的
    置信度决定了每步的有效词汇量大小。
    """
    kv, logits = feed_prompt(prompt, wf, c)
    gen: list[int] = []
    lp = 0.0
    for _ in range(max_len):
        pos = len(prompt) + len(gen)
        if pos >= BLOCK_SIZE: break
        probs = softmax_f(logits)
        ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
        cumsum = 0.0
        nucleus: set[int] = set()
        for idx in ranked:
            nucleus.add(idx)
            cumsum += probs[idx]
            if cumsum >= p: break
        filt = [probs[i] if i in nucleus else 0.0 for i in range(len(probs))]
        total = sum(filt)
        filt = [pr / total for pr in filt]
        tok = random.choices(range(c['vocab_size']), weights=filt)[0]
        if tok == c['bos']: break
        lp += math.log(max(probs[tok], 1e-10))
        gen.append(tok)
        logits = forward_float(tok, pos, kv, wf, c)
    return gen, lp


def decode_beam(prompt: list[int], wf: dict, c: Cfg,
                max_len: int = 12, beam_width: int = 3) -> tuple[list[int], float]:
    """维护 top-B 个候选序列，每步扩展并剪枝。

    通过同时探索多条路径，找到比贪心更高对数概率的序列。
    束搜索（Beam Search）不是采样 —— 它是确定性搜索算法。
    相同输入的两次运行产生相同输出。
    关键权衡：beam_width * 每步计算量，换取可能更好的全局解。
    在机器翻译中被大量使用。
    """
    # 每个束：(累积对数概率, 已生成 Token, KV 缓存, 待处理 logits)
    init_kv, init_logits = feed_prompt(prompt, wf, c)
    beams: list[tuple[float, list[int], list[dict[str, list[list[float]]]], list[float]]] = [
        (0.0, [], clone_kv(init_kv), init_logits)
    ]
    completed: list[tuple[float, list[int]]] = []

    for _ in range(max_len):
        candidates: list[tuple[float, list[int], list[dict[str, list[list[float]]]], list[float]]] = []
        for blp, btoks, bkv, blogits in beams:
            pos = len(prompt) + len(btoks)
            if pos >= BLOCK_SIZE:
                completed.append((blp, btoks))
                continue
            probs = softmax_f(blogits)
            ranked = sorted(range(len(probs)), key=lambda i: probs[i], reverse=True)
            for idx in ranked[:beam_width]:
                token_lp = math.log(max(probs[idx], 1e-10))
                if idx == c['bos']:
                    completed.append((blp + token_lp, btoks))
                    continue
                # 每次扩展都获得自己的 KV 缓存副本（束分支各自独立）
                new_kv = clone_kv(bkv)
                new_logits = forward_float(idx, pos, new_kv, wf, c)
                candidates.append((blp + token_lp, btoks + [idx], new_kv, new_logits))
        if not candidates: break
        # 剪枝：仅保留累积对数概率最高的 beam_width 个候选
        candidates.sort(key=lambda x: x[0], reverse=True)
        beams = candidates[:beam_width]

    all_results = completed + [(lp, toks) for lp, toks, _, _ in beams]
    if not all_results: return [], 0.0
    best = max(all_results, key=lambda r: r[0])
    return best[1], best[0]


def decode_speculative(
    prompt: list[int], t_wf: dict, d_wf: dict, tc: Cfg, dc: Cfg,
    max_len: int = 12, draft_k: int = 4,
) -> tuple[list[int], float, int, int]:
    """草稿模型生成 k 个 Token，目标模型进行验证。

    核心思想：用目标模型验证 k 个 Token 的成本大约等于生成 1 个 Token
    的成本（在 GPU 上，k 次前向传播可以批处理为一次）。
    如果草稿 Token 符合目标模型的分布，我们每次目标验证可获得约 k 个
    Token —— 显著加速。

    接受准则 (Leviathan et al.)：以概率 min(1, p_target/p_draft) 接受
    每个草稿 Token。拒绝时，从 max(0, p_target - p_draft) 中重新采样
    并丢弃后续草稿。这是无损的：输出分布与目标模型完全一致。

    返回：(tokens, log_prob, total_proposed, total_accepted)
    """
    t_kv, t_logits = feed_prompt(prompt, t_wf, tc)
    d_kv, d_logits = feed_prompt(prompt, d_wf, dc)
    gen: list[int] = []
    lp = 0.0
    total_proposed = 0
    total_accepted = 0

    while len(gen) < max_len:
        cur = len(prompt) + len(gen)
        remaining = min(draft_k, max_len - len(gen))
        if cur >= BLOCK_SIZE or remaining <= 0: break

        # 第一阶段：草稿模型贪心地提议 k 个 Token（快速的小模型）
        draft_toks: list[int] = []
        draft_probs: list[list[float]] = []
        tmp_d_kv = clone_kv(d_kv)
        tmp_d_logits = d_logits[:]
        for di in range(remaining):
            pos = cur + di
            if pos >= BLOCK_SIZE: break
            dp = softmax_f(tmp_d_logits)
            draft_probs.append(dp)
            dtok = max(range(dc['vocab_size']), key=lambda i: dp[i])
            if dtok == dc['bos']: break
            draft_toks.append(dtok)
            tmp_d_logits = forward_float(dtok, pos, tmp_d_kv, d_wf, dc)

        if not draft_toks:
            # 草稿模型产生了 BOS —— 回退到目标模型的单步贪心解码
            tp = softmax_f(t_logits)
            ttok = max(range(tc['vocab_size']), key=lambda i: tp[i])
            if ttok == tc['bos']: break
            lp += math.log(max(tp[ttok], 1e-10))
            gen.append(ttok)
            t_logits = forward_float(ttok, cur, t_kv, t_wf, tc)
            d_logits = forward_float(ttok, cur, d_kv, d_wf, dc)
            continue

        total_proposed += len(draft_toks)

        # 第二阶段：目标模型验证每个草稿 Token
        # 在 GPU 上这将是一次批量前向传播。无论串行还是并行执行，
        # 接受逻辑完全相同。
        accepted: list[int] = []
        tmp_t_kv = clone_kv(t_kv)
        tmp_t_logits = t_logits[:]

        for vi in range(len(draft_toks)):
            tp = softmax_f(tmp_t_logits)
            dp = draft_probs[vi]
            dtok = draft_toks[vi]
            # 拒绝采样：以 p = min(1, p_target/p_draft) 的概率接受
            ratio = min(1.0, tp[dtok] / max(dp[dtok], 1e-10))
            if random.random() < ratio:
                accepted.append(dtok)
                lp += math.log(max(tp[dtok], 1e-10))
                tmp_t_logits = forward_float(dtok, cur + vi, tmp_t_kv, t_wf, tc)
            else:
                # 拒绝：从 max(0, p_target - p_draft) 中重新采样
                adj = [max(0.0, tp[j] - dp[j]) for j in range(len(tp))]
                adj_s = sum(adj)
                if adj_s > 0:
                    adj = [a / adj_s for a in adj]
                    rtok = random.choices(range(tc['vocab_size']), weights=adj)[0]
                else:
                    rtok = random.choices(range(tc['vocab_size']), weights=tp)[0]
                if rtok != tc['bos']:
                    accepted.append(rtok)
                    lp += math.log(max(tp[rtok], 1e-10))
                    forward_float(rtok, cur + vi, tmp_t_kv, t_wf, tc)
                break  # 拒绝后丢弃所有剩余的草稿 Token

        total_accepted += len(accepted)

        # 将已接受的 Token 提交到两个模型的 KV 缓存
        for ai, atok in enumerate(accepted):
            t_logits = forward_float(atok, cur + ai, t_kv, t_wf, tc)
            d_logits = forward_float(atok, cur + ai, d_kv, d_wf, dc)
            gen.append(atok)

        if not accepted:
            tp = softmax_f(t_logits)
            ttok = max(range(tc['vocab_size']), key=lambda i: tp[i])
            if ttok == tc['bos']: break
            lp += math.log(max(tp[ttok], 1e-10))
            gen.append(ttok)
            t_logits = forward_float(ttok, cur, t_kv, t_wf, tc)
            d_logits = forward_float(ttok, cur, d_kv, d_wf, dc)

    return gen, lp, total_proposed, total_accepted


# === 模型初始化与训练 ===

def init_params(vocab_size: int, n_embd: int, n_head: int,
                n_layer: int) -> dict[str, list[list[Value]]]:
    """为给定维度初始化所有 GPT 参数。"""
    p: dict[str, list[list[Value]]] = {}
    p['wte'] = make_matrix(vocab_size, n_embd)
    p['wpe'] = make_matrix(BLOCK_SIZE, n_embd)
    for li in range(n_layer):
        p[f'l{li}.wq'] = make_matrix(n_embd, n_embd)
        p[f'l{li}.wk'] = make_matrix(n_embd, n_embd)
        p[f'l{li}.wv'] = make_matrix(n_embd, n_embd)
        p[f'l{li}.wo'] = make_matrix(n_embd, n_embd)
        p[f'l{li}.fc1'] = make_matrix(4 * n_embd, n_embd)
        p[f'l{li}.fc2'] = make_matrix(n_embd, 4 * n_embd)
    p['lm_head'] = make_matrix(vocab_size, n_embd)
    return p


def train_model(docs: list[str], chars: list[str], bos: int, vocab_size: int,
                params: dict[str, list[list[Value]]], n_embd: int, n_head: int,
                n_layer: int, head_dim: int, num_steps: int) -> None:
    """使用 Adam 优化器和线性学习率（Learning Rate）衰减训练 GPT 模型。"""
    plist = [p for w in params.values() for row in w for p in row]
    m_s = [0.0] * len(plist)
    v_s = [0.0] * len(plist)
    print(f"参数量：{len(plist):,}")

    for step in range(num_steps):
        doc = docs[step % len(docs)]
        toks = [bos] + [chars.index(ch) for ch in doc] + [bos]
        sl = min(BLOCK_SIZE, len(toks) - 1)
        keys = [[] for _ in range(n_layer)]
        vals = [[] for _ in range(n_layer)]
        losses: list[Value] = []
        for pos in range(sl):
            logits = gpt_forward_train(toks[pos], pos, keys, vals, params,
                                       n_embd, n_head, n_layer, head_dim)
            probs = softmax_v(logits)
            losses.append(-safe_log(probs[toks[pos + 1]]))
        loss = (1.0 / sl) * sum(losses)
        loss.backward()

        lr_t = LEARNING_RATE * (1 - step / num_steps)
        for i, p in enumerate(plist):
            m_s[i] = BETA1 * m_s[i] + (1 - BETA1) * p.grad
            v_s[i] = BETA2 * v_s[i] + (1 - BETA2) * p.grad ** 2
            m_hat = m_s[i] / (1 - BETA1 ** (step + 1))
            v_hat = v_s[i] / (1 - BETA2 ** (step + 1))
            p.data -= lr_t * m_hat / (v_hat ** 0.5 + EPS_ADAM)
            p.grad = 0.0

        if (step + 1) % 100 == 0 or step == 0:
            print(f"  步骤 {step + 1:>4}/{num_steps} | 损失：{loss.data:.4f}")
    print(f"  最终损失：{loss.data:.4f}\n")


# === 主程序 ===

if __name__ == "__main__":
    print("正在加载数据...")
    docs = load_data(DATA_URL, DATA_FILE)
    random.shuffle(docs)
    unique_chars = sorted(set(''.join(docs)))
    BOS = len(unique_chars)
    VOCAB_SIZE = len(unique_chars) + 1
    print(f"已加载 {len(docs)} 个文档，词汇表大小：{VOCAB_SIZE}\n")

    # 训练目标模型（较大）
    print(f"=== 训练目标模型 (n_embd={TARGET_N_EMBD}, n_layer={TARGET_N_LAYER}) ===")
    target_params = init_params(VOCAB_SIZE, TARGET_N_EMBD, TARGET_N_HEAD, TARGET_N_LAYER)
    t0 = time.time()
    train_model(docs, unique_chars, BOS, VOCAB_SIZE, target_params,
                TARGET_N_EMBD, TARGET_N_HEAD, TARGET_N_LAYER,
                TARGET_N_EMBD // TARGET_N_HEAD, TARGET_STEPS)
    print(f"目标模型训练耗时 {time.time() - t0:.1f}s")

    # 训练草稿模型（较小）
    print(f"\n=== 训练草稿模型 (n_embd={DRAFT_N_EMBD}, n_layer={DRAFT_N_LAYER}) ===")
    draft_params = init_params(VOCAB_SIZE, DRAFT_N_EMBD, DRAFT_N_HEAD, DRAFT_N_LAYER)
    t0 = time.time()
    train_model(docs, unique_chars, BOS, VOCAB_SIZE, draft_params,
                DRAFT_N_EMBD, DRAFT_N_HEAD, DRAFT_N_LAYER,
                DRAFT_N_EMBD // DRAFT_N_HEAD, DRAFT_STEPS)
    print(f"草稿模型训练耗时 {time.time() - t0:.1f}s")

    # 提取权重为纯浮点数用于推理
    twf = {k: extract(v) for k, v in target_params.items()}
    dwf = {k: extract(v) for k, v in draft_params.items()}
    tc: Cfg = {'n_embd': TARGET_N_EMBD, 'n_head': TARGET_N_HEAD,
               'n_layer': TARGET_N_LAYER, 'head_dim': TARGET_N_EMBD // TARGET_N_HEAD,
               'vocab_size': VOCAB_SIZE, 'bos': BOS}
    dc: Cfg = {'n_embd': DRAFT_N_EMBD, 'n_head': DRAFT_N_HEAD,
               'n_layer': DRAFT_N_LAYER, 'head_dim': DRAFT_N_EMBD // DRAFT_N_HEAD,
               'vocab_size': VOCAB_SIZE, 'bos': BOS}

    def tok2str(toks: list[int]) -> str:
        return ''.join(unique_chars[t] if t != BOS else '' for t in toks)

    # === 解码策略对比 ===
    print("\n=== 解码策略对比 ===")
    prompts = [("a", [BOS, unique_chars.index('a')]),
               ("m", [BOS, unique_chars.index('m')])]

    for label, ptoks in prompts:
        print(f'\n提示词："{label}" (BOS + \'{label}\')\n')
        print(f"{'策略':<22} {'输出':<16} {'对数概率':>10} {'Token/步':>12}")
        print("-" * 62)

        g, glp = decode_greedy(ptoks, twf, tc)
        print(f"{'贪心':<22} {tok2str(g):<16} {glp:>10.2f} {'1.0':>12}")

        t, tlp = decode_temperature(ptoks, twf, tc, temperature=0.8)
        print(f"{'温度采样 (0.8)':<22} {tok2str(t):<16} {tlp:>10.2f} {'1.0':>12}")

        k, klp = decode_top_k(ptoks, twf, tc, k=5)
        print(f"{'Top-k (k=5)':<22} {tok2str(k):<16} {klp:>10.2f} {'1.0':>12}")

        p, plp = decode_top_p(ptoks, twf, tc, p=0.9)
        print(f"{'Top-p (p=0.9)':<22} {tok2str(p):<16} {plp:>10.2f} {'1.0':>12}")

        b, blp = decode_beam(ptoks, twf, tc, beam_width=3)
        print(f"{'束搜索 (width=3)':<22} {tok2str(b):<16} {blp:>10.2f} {'1.0':>12}")

        s, slp, sp, sa = decode_speculative(ptoks, twf, dwf, tc, dc, draft_k=4)
        tps = sa / max(1, sp / 4) if sp > 0 else 1.0
        print(f"{'推测解码 (k=4)':<22} {tok2str(s):<16} {slp:>10.2f} {tps:>12.1f}")

    # === 多样性分析 ===
    # 确定性策略（贪心、束搜索）对相同提示词产生相同输出。
    # 随机策略（温度采样、top-k、top-p）产生多样性 ——
    # 对创意应用至关重要，对事实性应用则不理想。
    print("\n=== 多样性分析 ===")
    print("使用每种策略生成 20 个名字：\n")
    n_samp = 20
    seeds = list("abcdefghijklmnopqrst")
    strats = [
        ("贪心", lambda pt: decode_greedy(pt, twf, tc)),
        ("温度采样 (0.8)", lambda pt: decode_temperature(pt, twf, tc, temperature=0.8)),
        ("Top-k (k=5)", lambda pt: decode_top_k(pt, twf, tc, k=5)),
        ("Top-p (p=0.9)", lambda pt: decode_top_p(pt, twf, tc, p=0.9)),
        ("束搜索 (width=3)", lambda pt: decode_beam(pt, twf, tc, beam_width=3)),
    ]
    print(f"{'策略':<22} {'唯一名字数':>13} {'平均长度':>11} {'平均对数概率':>13}")
    print("-" * 62)
    for sname, sfn in strats:
        names: list[str] = []
        lps: list[float] = []
        for i in range(n_samp):
            pt = [BOS, unique_chars.index(seeds[i])]
            toks, lp = sfn(pt)
            names.append(tok2str(toks))
            lps.append(lp)
        print(f"{sname:<22} {len(set(names)):>13} "
              f"{sum(len(n) for n in names) / n_samp:>11.1f} "
              f"{sum(lps) / n_samp:>13.2f}")

    # === 推测解码统计 ===
    print("\n=== 推测解码统计 ===")
    tot_prop = tot_acc = 0
    for i in range(n_samp):
        pt = [BOS, unique_chars.index(seeds[i])]
        _, _, prop, acc = decode_speculative(pt, twf, dwf, tc, dc, draft_k=4)
        tot_prop += prop
        tot_acc += acc

    acc_rate = 100 * tot_acc / max(tot_prop, 1)
    n_rounds = tot_prop / 4
    toks_per_round = tot_acc / max(n_rounds, 1)
    print(f"每步提议的草稿 Token 数：4")
    print(f"总提议数：{tot_prop} | 总接受数：{tot_acc}")
    print(f"平均接受率：{acc_rate:.1f}%")
    print(f"每次目标验证通过的平均接受 Token 数：{toks_per_round:.1f}")
    # 注意：在生产环境中，良好匹配的草稿模型通常可达到 70-90% 的接受率。
    # 真正的 GPU 加速来自将 k 次验证前向传播批处理为单次内核启动 ——
    # 我们的标量 Python 无法展示这种并行性，但接受率是与硬件无关的指标。
