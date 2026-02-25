"""
所有重要的注意力机制（Attention）变体并排对比：MHA、GQA、MQA 和滑动窗口如何在
内存、计算和表示能力之间进行权衡，使用相同的输入。
"""
# 参考文献：Vaswani 等人，"Attention Is All You Need"（2017），缩放点积注意力和
# 多头注意力（Multi-Head Attention）。Shazeer，"Fast Transformer Decoding"（2019），
# 多查询注意力。Ainslie 等人，"GQA: Training Generalized Multi-Query Transformer
# Models from Multi-Head Checkpoints"（2023）。Beltagy 等人，"Longformer"（2020），
# 滑动窗口注意力。

from __future__ import annotations

import math
import random
import time

random.seed(42)

# === 常量与超参数 ===

SEQ_LEN = 32
D_MODEL = 64
N_HEADS = 4
HEAD_DIM = D_MODEL // N_HEADS  # = 16
N_KV_HEADS_GQA = 2
WINDOW_SIZE = 8

# 提示：生产级 Transformer 使用 d_model=4096+、32-128 个头、seq_len=8192+。
# 这些小维度保留了所有算法细节，同时保持运行速度。


# === 辅助函数 ===
# 基于纯 Python 列表的列表的矩阵操作——注意力机制（Attention）所依赖的线性代数基础。

def rand_matrix(rows: int, cols: int) -> list[list[float]]:
    """使用类 Xavier 的 1/sqrt(cols) 缩放生成随机矩阵，防止 Softmax 饱和。"""
    s = 1.0 / math.sqrt(cols)
    return [[random.gauss(0, s) for _ in range(cols)] for _ in range(rows)]


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """A[m,k] @ B[k,n] -> C[m,n]。每种注意力变体的主要计算开销。"""
    k = len(a[0])
    n = len(b[0])
    # 预转置 B，使内层循环按行连续访问
    bt = [[b[r][c] for r in range(k)] for c in range(n)]
    return [[sum(a[i][p] * bt[j][p] for p in range(k)) for j in range(n)]
            for i in range(len(a))]


def transpose(m: list[list[float]]) -> list[list[float]]:
    return [[m[r][c] for r in range(len(m))] for c in range(len(m[0]))]


def softmax_row(row: list[float]) -> list[float]:
    """稳定 Softmax：减去最大值防止 exp() 溢出。
    exp(x-c)/sum(exp(x_j-c)) = exp(x)/sum(exp(x_j))，对任意常数 c 成立。"""
    mx = max(row)
    exps = [math.exp(x - mx) for x in row]
    s = sum(exps)
    return [e / s for e in exps]


def flatten(m: list[list[float]]) -> list[float]:
    return [v for row in m for v in row]


def cosine_sim(a: list[float], b: list[float]) -> float:
    """向量间的方向一致性，忽略幅度。"""
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(x * x for x in b))
    return dot / (na * nb) if na > 1e-12 and nb > 1e-12 else 0.0


def avg_head_weights(
    w: list[list[float]], head_dim: int, n_heads: int, n_kv_heads: int
) -> list[list[float]]:
    """通过对 MHA 头组取平均来导出缩减的 KV 权重（Ainslie 等人 2023）。
    用于从 MHA 转换为 GQA/MQA 时，对每组内的 KV 列进行均值池化。"""
    gs = n_heads // n_kv_heads
    d = len(w)
    kv_dim = n_kv_heads * head_dim
    result = [[0.0] * kv_dim for _ in range(d)]
    for r in range(d):
        for g in range(n_kv_heads):
            for c in range(head_dim):
                result[r][g * head_dim + c] = sum(
                    w[r][(g * gs + h) * head_dim + c] for h in range(gs)
                ) / gs
    return result


# === 注意力变体 ===

def vanilla_attention(
    q: list[list[float]], k: list[list[float]], v: list[list[float]]
) -> list[list[float]]:
    """缩放点积注意力：softmax(Q @ K^T / sqrt(d_k)) @ V

    sqrt(d_k) 缩放至关重要：如果没有它，点积会与 d_k 成正比增长，将 Softmax
    推向饱和（接近 one-hot 输出）。除以 sqrt(d_k) 可以保持方差约为 1.0，
    使 Softmax 产生有用的概率分布。"""
    scale = 1.0 / math.sqrt(len(q[0]))
    # scores[i][j] = 位置 i 对位置 j 的注意力得分
    scores = [[v * scale for v in row] for row in matmul(q, transpose(k))]
    weights = [softmax_row(row) for row in scores]
    return matmul(weights, v)


def multi_head_attention(
    x: list[list[float]], w_q: list[list[float]], w_k: list[list[float]],
    w_v: list[list[float]], w_o: list[list[float]], n_heads: int,
) -> list[list[float]]:
    """MHA(X) = Concat(head_1, ..., head_h) @ W_O
    其中 head_i = Attention(X @ W_Q_i, X @ W_K_i, X @ W_V_i)

    为什么要多头？每个头学习不同的"相关性"概念——句法、语义、位置。
    总注意力 FLOPs 等于单头；只是将 d_model 分配到各头。收益在于表示能力。"""
    seq_len = len(x)
    hd = len(x[0]) // n_heads
    q_full, k_full, v_full = matmul(x, w_q), matmul(x, w_k), matmul(x, w_v)

    heads = []
    for h in range(n_heads):
        lo, hi = h * hd, (h + 1) * hd
        heads.append(vanilla_attention(
            [r[lo:hi] for r in q_full], [r[lo:hi] for r in k_full],
            [r[lo:hi] for r in v_full]))

    # 拼接各头，然后投影。W_O 是跨头信息混合发生的地方。
    concat = [[c for h in heads for c in h[i]] for i in range(seq_len)]
    return matmul(concat, w_o)


def grouped_query_attention(
    x: list[list[float]], w_q: list[list[float]], w_k_r: list[list[float]],
    w_v_r: list[list[float]], w_o: list[list[float]],
    n_heads: int, n_kv_heads: int,
) -> list[list[float]]:
    """GQA：将查询头分组，共享 KV 投影。
    4 个查询头和 2 个 KV 头时，头 0-1 共享一组 KV，头 2-3 共享另一组。

    为什么有效：在训练好的 MHA 模型中，各头的 KV 表示高度相关。GQA 利用了
    这种冗余——共享 KV 头几乎不损失质量，同时按比例减少 KV 缓存（KV-Cache）内存。
    LLaMA 2 70B 使用 GQA，64 个查询头对应 8 个 KV 头。"""
    seq_len = len(x)
    hd = len(x[0]) // n_heads
    gs = n_heads // n_kv_heads  # 每个 KV 组的查询头数

    q_full = matmul(x, w_q)
    k_r, v_r = matmul(x, w_k_r), matmul(x, w_v_r)

    heads = []
    for h in range(n_heads):
        q_lo, q_hi = h * hd, (h + 1) * hd
        g = h // gs  # KV 组索引
        kv_lo, kv_hi = g * hd, (g + 1) * hd
        heads.append(vanilla_attention(
            [r[q_lo:q_hi] for r in q_full], [r[kv_lo:kv_hi] for r in k_r],
            [r[kv_lo:kv_hi] for r in v_r]))

    concat = [[c for h in heads for c in h[i]] for i in range(seq_len)]
    return matmul(concat, w_o)


def multi_query_attention(
    x: list[list[float]], w_q: list[list[float]], w_k_s: list[list[float]],
    w_v_s: list[list[float]], w_o: list[list[float]], n_heads: int,
) -> list[list[float]]:
    """MQA：所有查询头共享单个 KV 头（即 n_kv=1 的 GQA）。

    在自回归解码时，KV 缓存（KV-Cache）的规模为 O(layers*heads*seq*hd)。
    MQA 将其缩减为 O(layers*seq*hd)——减少了 heads 倍。
    PaLM、Falcon 和 StarCoder 使用 MQA 来节省内存。
    代价：所有头共享同一个 KV 视图，降低了表示多样性。"""
    seq_len = len(x)
    hd = len(x[0]) // n_heads

    q_full = matmul(x, w_q)
    k_s, v_s = matmul(x, w_k_s), matmul(x, w_v_s)  # [seq_len, head_dim]

    heads = []
    for h in range(n_heads):
        lo, hi = h * hd, (h + 1) * hd
        # 每个头都复用相同的 K、V——这就是 MQA 的核心思想
        heads.append(vanilla_attention([r[lo:hi] for r in q_full], k_s, v_s))

    concat = [[c for h in heads for c in h[i]] for i in range(seq_len)]
    return matmul(concat, w_o)


def sliding_window_attention(
    q: list[list[float]], k: list[list[float]], v: list[list[float]],
    window_size: int,
) -> list[list[float]]:
    """每个位置只关注最近的 w 个前驱位置：O(n*w) 而非 O(n^2)。

    为什么局部注意力有效：大多数相关上下文在附近。对 100K 个 Token（词元）
    做全注意力会在远距离无关位置上浪费计算。

    提示：Mistral 7B 使用滑动窗口（w=4096）与全注意力层交替。
    Longformer 添加了稀疏全局 Token（词元）。这里是纯局部注意力。"""
    d_k = len(q[0])
    scale = 1.0 / math.sqrt(d_k)
    output = []
    for i in range(len(q)):
        start = max(0, i - window_size + 1)
        # 仅在窗口内计算得分——窗口外的位置从未被评估，而不是仅被遮蔽。
        # 这就是计算节省的来源。
        scores = [sum(q[i][d] * k[j][d] for d in range(d_k)) * scale
                  for j in range(start, i + 1)]
        weights = softmax_row(scores)
        row = [0.0] * d_k
        for idx, j in enumerate(range(start, i + 1)):
            for d in range(d_k):
                row[d] += weights[idx] * v[j][d]
        output.append(row)
    return output


# === FLOPs 和内存分析 ===
# FLOPs：乘加 = 2 FLOPs。内存：得分矩阵 / KV 缓存的峰值浮点数。
#
# 核心公式：
#   Vanilla:  4*n^2*d  (QK^T + attn@V，无投影)
#   MHA:      8*n*d^2 + 4*n^2*d  (投影 + 注意力)
#   GQA:      KV 投影节省 (2*n*d*(nkv*hd) 替代 K,V 的 2*n*d*d)
#   MQA:      最小 KV 投影 (K,V 为 2*n*d*hd)
#   Window:   8*n*d^2 + 4*n*w*d  (投影 + 局部注意力)

def compute_analysis(
    n: int, d: int, h: int, hd: int, nkv: int, w: int
) -> list[tuple[str, int, int]]:
    """返回每种变体的 (名称, FLOPs, 内存)。"""
    return [
        ("Vanilla (single-head)",
         4 * n * n * d,
         n * n),  # 完整的 n x n 得分矩阵

        (f"Multi-Head ({h} heads)",
         8 * n * d * d + 4 * n * n * d,
         n * n),  # 顺序处理：同一时间只有一个头的得分

        (f"GQA ({h}q, {nkv}kv heads)",
         2*n*d*d + 2*2*n*d*(nkv*hd) + 2*n*d*d + 4*n*n*d,
         2 * nkv * n * hd),  # KV 缓存：主要节省之处

        (f"MQA ({h}q, 1kv head)",
         2*n*d*d + 2*2*n*d*hd + 2*n*d*d + 4*n*n*d,
         2 * n * hd),  # 单个 KV 头

        (f"Sliding Window (w={w})",
         8 * n * d * d + 4 * n * w * d,
         n * w),  # 每个位置 w 个得分而非 n 个
    ]


# === 主程序：运行所有变体并比较 ===

if __name__ == "__main__":
    print("=== 注意力变体对比 ===\n")
    print(f"配置：seq_len={SEQ_LEN}, d_model={D_MODEL}, n_heads={N_HEADS}, "
          f"head_dim={HEAD_DIM}, n_kv_heads_gqa={N_KV_HEADS_GQA}, "
          f"window_size={WINDOW_SIZE}\n")

    x = rand_matrix(SEQ_LEN, D_MODEL)
    w_q = rand_matrix(D_MODEL, D_MODEL)
    w_k = rand_matrix(D_MODEL, D_MODEL)
    w_v = rand_matrix(D_MODEL, D_MODEL)
    w_o = rand_matrix(D_MODEL, D_MODEL)

    # 通过对 MHA 头组取平均来导出缩减的 KV 权重（Ainslie 等人 2023）。
    # 这模拟了 GQA 模型如何从 MHA 检查点（Checkpoint）初始化，确保 GQA/MQA
    # 的输出近似于 MHA，而非不相关的随机投影。
    w_k_gqa = avg_head_weights(w_k, HEAD_DIM, N_HEADS, N_KV_HEADS_GQA)
    w_v_gqa = avg_head_weights(w_v, HEAD_DIM, N_HEADS, N_KV_HEADS_GQA)
    w_k_mqa = avg_head_weights(w_k, HEAD_DIM, N_HEADS, 1)
    w_v_mqa = avg_head_weights(w_v, HEAD_DIM, N_HEADS, 1)

    results: dict[str, tuple[list[list[float]], float]] = {}

    def run(name: str, fn, *args) -> None:
        t0 = time.time()
        out = fn(*args)
        results[name] = (out, (time.time() - t0) * 1000)

    run("Vanilla (single-head)", vanilla_attention, x, x, x)
    run(f"Multi-Head ({N_HEADS} heads)",
        multi_head_attention, x, w_q, w_k, w_v, w_o, N_HEADS)
    run(f"GQA ({N_HEADS}q, {N_KV_HEADS_GQA}kv heads)",
        grouped_query_attention, x, w_q, w_k_gqa, w_v_gqa, w_o,
        N_HEADS, N_KV_HEADS_GQA)
    run(f"MQA ({N_HEADS}q, 1kv head)",
        multi_query_attention, x, w_q, w_k_mqa, w_v_mqa, w_o, N_HEADS)

    # 滑动窗口：使用完整 MHA 权重投影，然后将注意力限制在局部窗口内。
    # 这将窗口化效果与投影差异隔离开来。
    q_p, k_p, v_p = matmul(x, w_q), matmul(x, w_k), matmul(x, w_v)
    t0 = time.time()
    sw = sliding_window_attention(q_p, k_p, v_p, WINDOW_SIZE)
    sw_out = matmul(sw, w_o)
    results[f"Sliding Window (w={WINDOW_SIZE})"] = (sw_out, (time.time() - t0) * 1000)

    # 验证：所有输出中不存在 NaN 或 Inf
    all_valid = True
    for name, (out, _) in results.items():
        flat = flatten(out)
        if any(math.isnan(v) or math.isinf(v) for v in flat):
            print(f"  警告：{name} 存在数值问题")
            all_valid = False
    print(f"数值有效性：{'所有输出均正常' if all_valid else '检测到问题'}\n")

    # 与 MHA 的余弦相似度——衡量每种变体相对于完整多头注意力保留了多少信息
    mha_key = f"Multi-Head ({N_HEADS} heads)"
    mha_flat = flatten(results[mha_key][0])
    sims = {n: cosine_sim(flatten(o), mha_flat) for n, (o, _) in results.items()}

    # 分析成本模型
    analysis = compute_analysis(SEQ_LEN, D_MODEL, N_HEADS, HEAD_DIM,
                                N_KV_HEADS_GQA, WINDOW_SIZE)

    # --- 打印对比表格 ---
    hdr = (f"{'Variant':<28} {'FLOPs':>12} {'Memory':>10} "
           f"{'Cos Sim':>10} {'Time(ms)':>10}")
    print(hdr)
    print("-" * len(hdr))
    for name, flops, mem in analysis:
        cs = sims.get(name, 0.0)
        ms = results[name][1] if name in results else 0.0
        print(f"{name:<28} {flops:>12,} {mem:>10,} {cs:>10.4f} {ms:>10.2f}")

    # --- 总结 ---
    print("\n=== 关键要点 ===\n")
    print("1. MHA 和 vanilla 共享注意力 FLOPs (4*n^2*d)。MHA 增加了投影")
    print("   开销 (8*n*d^2)，但获得了多种学习到的注意力模式。")
    print(f"2. GQA 将 KV 内存减少 {N_HEADS // N_KV_HEADS_GQA} 倍"
          f"（{N_HEADS}->{N_KV_HEADS_GQA} 个 KV 头），输出仍接近 MHA。")
    print(f"3. MQA 将 KV 内存减少 {N_HEADS} 倍（{N_HEADS}->1 个 KV 头）——最大节省，")
    print("   但质量损失更大，因为所有头共享同一个 KV 视图。")
    print(f"4. 滑动窗口 (w={WINDOW_SIZE}) 使注意力从 O(n^2) 变为 O(n*w)，")
    print(f"   在 seq_len={SEQ_LEN} 时便宜 {SEQ_LEN // WINDOW_SIZE} 倍。"
          "当局部性占主导时有效。")
    print("\n生产系统组合使用这些方法：Mistral 使用滑动窗口 + GQA，")
    print("LLaMA 2 使用 GQA，PaLM/Falcon 使用 MQA。根据瓶颈选择：")
    print("计算（窗口）、内存（MQA/GQA）或两者都不是（完整 MHA）。")
