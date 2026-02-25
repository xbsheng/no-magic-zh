"""
位置信息如何通过旋转矩阵融入注意力——为什么 RoPE（旋转位置编码）
取代了所有现代 LLM 中的可学习嵌入。
"""
# 参考文献：Su 等人，"RoFormer: Enhanced Transformer with Rotary Position Embedding"（2021）
# Vaswani 等人，"Attention Is All You Need"（2017），正弦基线。
# 所有现代开源 LLM（LLaMA、Mistral、Gemma、Qwen、DeepSeek）都使用 RoPE 或其变体。

from __future__ import annotations

import math
import random

random.seed(42)

# === 常量 ===

D_MODEL = 64          # 嵌入（Embedding）维度
N_HEADS = 4           # 注意力头数量
HEAD_DIM = D_MODEL // N_HEADS  # = 16，必须为偶数以适应 RoPE 的成对旋转
SEQ_LEN = 32          # 演示用序列长度
MAX_POS = 64          # 可学习嵌入的最大位置（训练范围）
BASE_THETA = 10000.0  # 原始论文中的 RoPE 基频

# 提示：生产级 LLM 使用 d_model=4096+、head_dim=128、seq_len=8192-128K。
# 这些小值保留了所有算法细节。


# === 辅助函数 ===

def rand_vector(d: int) -> list[float]:
    """单位方差初始化的随机向量。"""
    s = 1.0 / math.sqrt(d)
    return [random.gauss(0, s) for _ in range(d)]


def rand_matrix(rows: int, cols: int) -> list[list[float]]:
    """类 Xavier 缩放的随机矩阵。"""
    s = 1.0 / math.sqrt(cols)
    return [[random.gauss(0, s) for _ in range(cols)] for _ in range(rows)]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def softmax(row: list[float]) -> list[float]:
    """数值稳定的 Softmax。"""
    mx = max(row)
    exps = [math.exp(x - mx) for x in row]
    s = sum(exps)
    return [e / s for e in exps]


# === 正弦位置编码（Positional Encoding）（Vaswani 2017）===
# PE(pos, 2i)   = sin(pos / 10000^(2i/d))
# PE(pos, 2i+1) = cos(pos / 10000^(2i/d))
#
# 每个维度以不同频率振荡。低维度循环快（捕捉邻近位置），
# 高维度循环慢（捕捉全局位置）。
# 关键洞察：PE(pos+k) 可以表示为 PE(pos) 的线性函数，
# 这让模型可以学习关注相对偏移。但这种线性关系是近似的——
# 注意力得分 Q^T K 无法清晰地分解为仅关于 (m-n) 的函数。

def sinusoidal_encoding(pos: int, d: int) -> list[float]:
    """单个位置的固定正弦位置编码。"""
    pe = [0.0] * d
    for i in range(d // 2):
        # theta_i 随维度索引指数递减——
        # 每对捕捉不同的频率带
        theta = pos / (BASE_THETA ** (2 * i / d))
        pe[2 * i] = math.sin(theta)
        pe[2 * i + 1] = math.cos(theta)
    return pe


def apply_sinusoidal(vec: list[float], pos: int) -> list[float]:
    """将正弦编码加到输入向量（加法方式，如原始 Transformer）。"""
    pe = sinusoidal_encoding(pos, len(vec))
    return [v + p for v, p in zip(vec, pe)]


# === 可学习位置嵌入（GPT-2 风格）===
# 可训练向量的查找表，每个位置索引一个。
# 简单且有效，但存在根本性限制：
#   1. 无法泛化到 max_pos 之外（硬性长度上限）
#   2. 位置信息是内容信号上的加性噪声
#   3. 无内建相对位置偏置——模型必须隐式学习
# GPT-2 和早期 GPT-3 使用此方法。

def make_learned_embeddings(max_pos: int, d: int) -> list[list[float]]:
    """初始化位置嵌入表（正常情况下通过训练学习，此处随机初始化）。"""
    return [rand_vector(d) for _ in range(max_pos)]


def apply_learned(vec: list[float], pos: int, table: list[list[float]]) -> list[float]:
    """加上可学习位置嵌入（加法方式，与正弦编码相同）。"""
    if pos >= len(table):
        # 超出训练范围——不存在有效嵌入。
        # 这就是长度外推的根本失败模式。
        return vec[:]
    return [v + e for v, e in zip(vec, table[pos])]


# === RoPE（旋转位置编码）— Su 等人 2021 ===
#
# 核心思想：不是将位置信息加到嵌入上，而是按位置依赖的角度旋转
# 查询和键向量。对于维度对 (2i, 2i+1)，旋转角度为 m * theta_i，其中：
#
#   theta_i = BASE^(-2i/d)    （与正弦编码相同的频率调度）
#
# 一对的旋转矩阵：
#   R(angle) = [[cos(angle), -sin(angle)],
#               [sin(angle),  cos(angle)]]
#
# 为什么比加性编码更好：
#
# 计算 Q_m^T K_n（位置 m 和 n 之间的注意力得分）时：
#   (R_m q)^T (R_n k) = q^T R_m^T R_n k = q^T R(n-m) k
#
# 旋转矩阵可以组合：R^T(m) @ R(n) = R(n-m)。这意味着注意力得分
# 仅取决于相对距离 (n-m)，而非绝对位置 m 和 n。这是平移不变性——
# "the cat sat" 无论出现在序列中的哪个位置，注意力模式都相同。
#
# 加性编码（正弦/可学习）不具有此属性，因为
# (q + pe_m)^T (k + pe_n) = q^T k + q^T pe_n + pe_m^T k + pe_m^T pe_n
# 交叉项 q^T pe_n 和 pe_m^T k 依赖于绝对位置。

def rope_frequencies(d: int, base: float = BASE_THETA) -> list[float]:
    """预计算 theta_i = base^(-2i/d)，用于每个维度对。

    这些是角频率——低索引对旋转快，高索引对旋转慢。
    与正弦编码相同的频率调度，但以乘法方式（旋转）
    而非加法方式应用。"""
    return [1.0 / (base ** (2 * i / d)) for i in range(d // 2)]


def apply_rope(vec: list[float], pos: int, freqs: list[float]) -> list[float]:
    """按位置依赖的角度旋转向量。

    对于每个连续对 (x_2i, x_{2i+1})，应用 2D 旋转：
      x_2i'    = x_2i * cos(pos * theta_i) - x_{2i+1} * sin(pos * theta_i)
      x_{2i+1}' = x_2i * sin(pos * theta_i) + x_{2i+1} * cos(pos * theta_i)

    这等价于乘以分块对角旋转矩阵
    R(pos) = diag(R_0(pos*theta_0), R_1(pos*theta_1), ..., R_{d/2-1}(pos*theta_{d/2-1}))
    """
    result = [0.0] * len(vec)
    for i, theta in enumerate(freqs):
        angle = pos * theta
        cos_a = math.cos(angle)
        sin_a = math.sin(angle)
        # 对 (2i, 2i+1) 对应用 2D 旋转
        result[2 * i] = vec[2 * i] * cos_a - vec[2 * i + 1] * sin_a
        result[2 * i + 1] = vec[2 * i] * sin_a + vec[2 * i + 1] * cos_a
    return result


def rope_attention_score(
    q: list[float], k: list[float], pos_q: int, pos_k: int, freqs: list[float]
) -> float:
    """计算位置 pos_q 处的 q 与位置 pos_k 处的 k 之间的注意力得分。

    score = (R(pos_q) @ q)^T @ (R(pos_k) @ k) / sqrt(d)
    因为 R^T(m) R(n) = R(n-m)，这等于 q^T R(pos_k - pos_q) k / sqrt(d)。
    得分仅取决于相对距离，而非绝对位置。"""
    q_rot = apply_rope(q, pos_q, freqs)
    k_rot = apply_rope(k, pos_k, freqs)
    return dot(q_rot, k_rot) / math.sqrt(len(q))


# === NTK 感知缩放 ===
#
# 问题：在上下文长度 L 上训练的 RoPE 在长度 L' > L 时失败，因为
# 高频旋转对完成了太多完整旋转，产生位置混叠。
#
# NTK 感知插值（Reddit 用户 "bloc97"，被 Code LLaMA 采用）：
# 不是线性插值位置（这会等比压缩所有频率，丢失细粒度位置信息），
# 而是缩放基频：
#
#   base' = base * alpha^(d/(d-2))
#
# 其中 alpha = L'/L（长度扩展比率）。
#
# 这展开了频率谱：高频（最先混叠的）被减慢得比低频（仍有余量的）更多。
# 结果是无需微调即可平滑外推。

def ntk_scaled_frequencies(
    d: int, base: float, scale_factor: float
) -> list[float]:
    """计算带 NTK 感知基频缩放的 RoPE 频率。

    scale_factor = 目标长度 / 训练长度（如 4x 扩展时为 4.0）。
    指数 d/(d-2) 确保频率调整分布在整个频谱上，
    而非均匀应用。"""
    scaled_base = base * (scale_factor ** (d / (d - 2)))
    return [1.0 / (scaled_base ** (2 * i / d)) for i in range(d // 2)]


# === 对比与演示 ===

def demonstrate_relative_position_property(freqs: list[float]) -> None:
    """RoPE 的决定性属性：注意力得分仅取决于 (m-n)。

    对于相同的 q 和 k 向量，score(pos=2, pos=5) 应等于
    score(pos=10, pos=13)，因为两者的相对距离都是 3。
    正弦编码和可学习嵌入不满足此属性。"""
    print("\n--- 相对位置属性 ---\n")
    d = len(freqs) * 2
    q = rand_vector(d)
    k = rand_vector(d)

    test_pairs = [(2, 5, 3), (10, 13, 3), (0, 3, 3), (50, 53, 3), (100, 103, 3)]

    print("RoPE 得分——不同绝对位置，相同相对距离 (3)：")
    rope_scores = []
    for m, n, _ in test_pairs:
        s = rope_attention_score(q, k, m, n, freqs)
        rope_scores.append(s)
        print(f"  score(pos={m:>3}, pos={n:>3}) = {s:.8f}")

    max_diff = max(abs(s - rope_scores[0]) for s in rope_scores)
    print(f"  最大偏差：{max_diff:.2e}（对精确相对编码应约为 0）")

    # 与正弦编码对比——相同实验
    print("\n正弦编码得分——相同位置对（加法编码，非纯相对）：")
    sin_scores = []
    scale = 1.0 / math.sqrt(d)
    for m, n, _ in test_pairs:
        q_enc = apply_sinusoidal(q, m)
        k_enc = apply_sinusoidal(k, n)
        s = dot(q_enc, k_enc) * scale
        sin_scores.append(s)
        print(f"  score(pos={m:>3}, pos={n:>3}) = {s:.8f}")

    max_diff_sin = max(abs(s - sin_scores[0]) for s in sin_scores)
    print(f"  最大偏差：{max_diff_sin:.2e}（非零——正弦编码不是纯相对的）")


def demonstrate_length_extrapolation(freqs: list[float]) -> None:
    """展示每种方法如何处理超出训练范围的位置。

    可学习嵌入完全失败（不存在未见位置的向量）。
    正弦编码平缓降级（固定公式在任何位置都有效）。
    RoPE 自然外推但会累积旋转——在极端长度下高频对可能混叠。
    NTK 缩放修复了这个问题。"""
    print("\n--- 长度外推 ---\n")
    d = len(freqs) * 2
    q = rand_vector(d)
    k = rand_vector(d)
    pos_table = make_learned_embeddings(MAX_POS, d)

    test_positions = [10, 32, 63, 100, 500, 2000]
    scale = 1.0 / math.sqrt(d)

    print(f"注意力得分：pos=0 处的 q 关注不同位置的 k")
    print(f"（可学习嵌入训练到 pos={MAX_POS}）\n")
    print(f"  {'pos_k':>6}  {'Sinusoidal':>12}  {'Learned':>12}  {'RoPE':>12}  {'NTK(4x)':>12}")
    print(f"  {'':->6}  {'':->12}  {'':->12}  {'':->12}  {'':->12}")

    # 4 倍上下文扩展的 NTK 频率
    ntk_freqs = ntk_scaled_frequencies(d, BASE_THETA, scale_factor=4.0)

    for pos in test_positions:
        # 正弦编码
        q_sin = apply_sinusoidal(q, 0)
        k_sin = apply_sinusoidal(k, pos)
        s_sin = dot(q_sin, k_sin) * scale

        # 可学习（超出 MAX_POS 时返回未修改的向量）
        q_lrn = apply_learned(q, 0, pos_table)
        k_lrn = apply_learned(k, pos, pos_table)
        s_lrn = dot(q_lrn, k_lrn) * scale
        lrn_str = f"{s_lrn:.6f}" if pos < MAX_POS else "N/A (OOB)"

        # RoPE
        s_rope = rope_attention_score(q, k, 0, pos, freqs)

        # NTK 缩放的 RoPE
        s_ntk = rope_attention_score(q, k, 0, pos, ntk_freqs)

        print(f"  {pos:>6}  {s_sin:>12.6f}  {lrn_str:>12}  {s_rope:>12.6f}  {s_ntk:>12.6f}")

    print(f"\n  可学习嵌入：超出 pos={MAX_POS} 后完全失效。")
    print(f"  RoPE：继续工作但高频对在极端范围旋转过快。")
    print(f"  NTK 缩放：减慢高频旋转，外推更平滑。")


def demonstrate_frequency_spectrum(freqs: list[float]) -> None:
    """可视化每个维度对在每个位置的旋转角度。

    低索引对（高频）区分邻近位置。
    高索引对（低频）区分远距离位置。
    这种多尺度编码是 RoPE 能同时捕捉局部和全局
    位置关系的原因。"""
    print("\n--- 频率谱 ---\n")
    d = len(freqs) * 2
    print(f"  每个维度对在位置 1 时的旋转角度（弧度）：")
    print(f"  {'Pair':>6}  {'theta_i':>12}  {'angle(pos=1)':>14}  {'wavelength':>12}")
    print(f"  {'':->6}  {'':->12}  {'':->14}  {'':->12}")

    for i, theta in enumerate(freqs):
        # 波长 = 完成一次完整 2*pi 旋转需要多少个位置
        wavelength = 2 * math.pi / theta
        print(f"  {f'({2*i},{2*i+1})':>6}  {theta:>12.6f}  {theta:>14.6f}  {wavelength:>12.1f}")

    print(f"\n  对 (0,1) 每 {2*math.pi/freqs[0]:.0f} 个位置完成一次完整旋转。")
    print(f"  对 ({d-2},{d-1}) 每 "
          f"{2*math.pi/freqs[-1]:.0f} 个位置完成一次完整旋转。")
    print(f"  这种几何间隔赋予 RoPE 多尺度位置敏感性。")


def demonstrate_ntk_scaling(freqs: list[float]) -> None:
    """对比标准 RoPE 频率与 NTK 缩放频率。"""
    print("\n--- NTK 感知缩放 ---\n")
    d = len(freqs) * 2

    print(f"  {'Scale':>6}  {'Scaled Base':>12}  {'theta_0':>12}  {'theta_last':>12}")
    print(f"  {'':->6}  {'':->12}  {'':->12}  {'':->12}")
    print(f"  {'1x':>6}  {BASE_THETA:>12.1f}  {freqs[0]:>12.6f}  {freqs[-1]:>12.10f}")

    for sf in [2.0, 4.0, 8.0]:
        ntk = ntk_scaled_frequencies(d, BASE_THETA, sf)
        scaled_base = BASE_THETA * (sf ** (d / (d - 2)))
        print(f"  {f'{sf:.0f}x':>6}  {scaled_base:>12.1f}  {ntk[0]:>12.6f}  {ntk[-1]:>12.10f}")

    print(f"\n  更高的缩放因子按比例减慢所有频率。")
    print(f"  d/(d-2) 指数将调整分布在整个频谱上。")


# === 主程序：运行所有演示 ===

if __name__ == "__main__":
    print("=== 位置编码对比：正弦 vs 可学习 vs RoPE ===\n")
    print(f"配置：d_model={D_MODEL}, n_heads={N_HEADS}, head_dim={HEAD_DIM}, "
          f"seq_len={SEQ_LEN}, max_pos={MAX_POS}, base={BASE_THETA}\n")

    freqs = rope_frequencies(HEAD_DIM)

    # --- 1. 相对位置属性（RoPE 的关键优势）---
    demonstrate_relative_position_property(freqs)

    # --- 2. 频率谱可视化 ---
    demonstrate_frequency_spectrum(freqs)

    # --- 3. 长度外推对比 ---
    demonstrate_length_extrapolation(freqs)

    # --- 4. NTK 感知缩放 ---
    demonstrate_ntk_scaling(freqs)

    # --- 5. RoPE 得分一致性检查 ---
    print("\n--- RoPE 得分一致性（数值验证）---\n")
    q_test = rand_vector(HEAD_DIM)
    k_test = rand_vector(HEAD_DIM)

    # 数值验证 R^T(m) R(n) = R(n-m)
    # score(m, n) 对任意 m, n 都应等于 score(0, n-m)
    test_cases = [(0, 5), (3, 8), (10, 15), (20, 25), (50, 55)]
    print("验证 score(m, n) == score(0, n-m)，相对距离为 5：")
    for m, n in test_cases:
        s_mn = rope_attention_score(q_test, k_test, m, n, freqs)
        s_0d = rope_attention_score(q_test, k_test, 0, n - m, freqs)
        match = abs(s_mn - s_0d) < 1e-10
        print(f"  score({m:>2},{n:>2}) = {s_mn:.10f}  "
              f"score(0,{n-m:>2}) = {s_0d:.10f}  匹配：{match}")

    # === 结果表 ===
    print("\n=== 位置编码对比总结 ===\n")
    print(f"  {'属性':<30}  {'正弦编码':>12}  {'可学习':>10}  {'RoPE':>10}")
    print(f"  {'':->30}  {'':->12}  {'':->10}  {'':->10}")
    print(f"  {'相对位置偏置':<30}  {'近似':>12}  {'无':>10}  {'精确':>10}")
    print(f"  {'长度外推':<30}  {'是（固定）':>12}  {'否':>10}  {'是*':>10}")
    print(f"  {'可训练参数':<30}  {'0':>12}  {f'{MAX_POS}*d':>10}  {'0':>10}")
    print(f"  {'应用方式':<30}  {'加法':>12}  {'加法':>10}  {'旋转':>10}")
    print(f"  {'生产使用':<30}  {'已过时':>12}  {'GPT-2':>10}  {'所有新模型':>10}")

    print(f"\n  * RoPE 可自然外推，但超过 2 倍扩展时受益于 NTK 缩放。")
    print(f"\n=== 关键要点 ===\n")
    print("1. RoPE 通过旋转而非加法编码位置。这使注意力得分")
    print("   取决于相对距离 (m-n)，而非绝对位置 m 和 n。")
    print("2. 旋转矩阵 R^T(m) R(n) = R(n-m) 是核心数学属性。")
    print("   正弦编码近似此属性但无法精确实现。")
    print("3. 可学习嵌入没有相对位置偏置，且无法外推到")
    print("   训练长度之外——RoPE 消除了这个硬性上限。")
    print("4. NTK 感知缩放通过调整基频来防止上下文长度扩展")
    print("   期间的高频混叠，被 Code LLaMA 等采用。")
    print("5. 所有主要开源 LLM（LLaMA、Mistral、Gemma、Qwen、DeepSeek）都使用")
    print("   RoPE。它胜出是因为相对位置偏置 + 零额外参数 +")
    print("   长度外推严格优于其他替代方案。")
