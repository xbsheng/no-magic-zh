"""
Flash Attention 计算的注意力结果与标准注意力完全相同，但通过分块处理 Q、K、V
并使用在线 Softmax，从不需要实例化完整的 N*N 得分矩阵。
"""
# 参考文献：Dao 等人，"FlashAttention: Fast and Memory-Efficient Exact Attention
# with IO-Awareness"（2022）。https://arxiv.org/abs/2205.14135
# 另见：Milakov & Gimelshein，"Online normalizer calculation for softmax"（2018）。

from __future__ import annotations

import math
import random
import time

random.seed(42)

# === 常量与配置 ===

D_HEAD = 16  # 头维度 (d_k = d_v)

# 测试配置：(序列长度, 块大小) 对。
# 多组配置验证正确性不是单一尺寸的偶然结果。
VERIFY_CONFIGS: list[tuple[int, int]] = [
    (32, 8),
    (64, 8),
    (64, 16),
    (48, 12),   # 非 2 的幂，测试余数处理
    (37, 8),    # N 不能整除 block_size——通用情况
]

# 内存对比表的序列长度
MEMORY_SEQ_LENS: list[int] = [16, 32, 64, 128, 256]
MEMORY_BLOCK_SIZES: list[int] = [4, 8, 16]

# 块大小效果表的参数
BLOCK_EFFECT_N = 64
BLOCK_EFFECT_SIZES: list[int] = [4, 8, 16, 32]

# 提示：这些都是为即时执行和可读输出而选择的小维度。
# 生产级 Flash Attention 使用 d=128、N=8192+、block_size=64-256（根据 GPU SRAM
# 容量调优）。算法完全相同，只是常数不同。


# === 辅助函数 ===
# 纯 Python 矩阵操作。无 NumPy，无技巧——只用显式循环，
# 使每次内存分配都可见可计数。

def rand_matrix(rows: int, cols: int) -> list[list[float]]:
    """使用 1/sqrt(cols) 缩放的随机矩阵，保持点积量级为 O(1)。

    若不缩放，QK^T 点积会随 d 增长，将 Softmax 推向饱和（接近 one-hot）。
    类 Xavier 初始化可防止这种情况。"""
    s = 1.0 / math.sqrt(cols)
    return [[random.gauss(0.0, s) for _ in range(cols)] for _ in range(rows)]


def matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]:
    """A[m,k] @ B[k,n] -> C[m,n]。"""
    m = len(a)
    k = len(a[0])
    n = len(b[0])
    # 转置 B 使内层循环访问连续行（在 C 中对缓存友好；
    # 在 Python 中无关紧要，但反映了 Flash Attention 在 GPU 上利用的模式）
    bt = [[b[r][c] for r in range(k)] for c in range(n)]
    return [
        [sum(a[i][p] * bt[j][p] for p in range(k)) for j in range(n)]
        for i in range(m)
    ]


def transpose(mat: list[list[float]]) -> list[list[float]]:
    rows = len(mat)
    cols = len(mat[0])
    return [[mat[r][c] for r in range(rows)] for c in range(cols)]


def softmax_rows(mat: list[list[float]]) -> list[list[float]]:
    """逐行 Softmax，带数值稳定性处理（减去行最大值）。

    softmax(x_i) = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))
    减去 max(x) 防止 exp() 溢出，同时保持分布不变。
    这是"两遍" Softmax：第一遍找最大值，第二遍计算 exp 和求和。"""
    result: list[list[float]] = []
    for row in mat:
        mx = max(row)
        exps = [math.exp(x - mx) for x in row]
        s = sum(exps)
        result.append([e / s for e in exps])
    return result


def max_abs_diff(a: list[list[float]], b: list[list[float]]) -> float:
    """两个矩阵之间逐元素的最大绝对差。"""
    return max(
        abs(a[i][j] - b[i][j])
        for i in range(len(a))
        for j in range(len(a[0]))
    )


# === 标准注意力 ===
# Flash Attention 所替代的教科书公式。计算它需要在内存中实例化
# 完整的 N*N 得分矩阵——这就是瓶颈。

def standard_attention(
    q: list[list[float]], k: list[list[float]], v: list[list[float]]
) -> tuple[list[list[float]], int]:
    """通过实例化完整的 N*N 得分矩阵计算注意力。

    步骤：
      S = Q @ K^T / sqrt(d)    -- 得分矩阵 [N, N]
      P = softmax(S, axis=-1)   -- 注意力权重（Attention） [N, N]，每行和为 1
      O = P @ V                 -- 输出 [N, d]

    峰值内存：S 占 N*N 个浮点数（P 形状相同，可原地覆盖 S）。
    这 O(N^2) 内存就是标准注意力在长序列上崩溃的原因。
    在 N=128K、float16 下，仅得分矩阵就需要 32 GB。

    返回 (output, peak_memory_floats)。"""
    n = len(q)
    d = len(q[0])
    scale = 1.0 / math.sqrt(d)

    # S = Q @ K^T——我们想避免实例化的 N*N 矩阵
    scores = matmul(q, transpose(k))

    # 在 Softmax 前缩放（等价于预先缩放 Q，但更清晰）
    scores = [[v * scale for v in row] for row in scores]

    # P = softmax(S)——仍然是 N*N
    weights = softmax_rows(scores)

    # O = P @ V——回到 [N, d]
    output = matmul(weights, v)

    # 峰值内存：N*N 的得分/权重矩阵
    peak_memory = n * n
    return output, peak_memory


# === FLASH ATTENTION ===
#
# Dao 等人的关键洞察：注意力可以分块计算，无需存储完整的 N*N 得分矩阵。
# 技巧是"在线 Softmax"，它在分块间维护运行时统计量（最大值和分母求和）。
#
# 为什么分块在 GPU 上重要（在本模拟中无关紧要）：
#   GPU 内存有两层：HBM（大，慢）和 SRAM（小，快）。
#   标准注意力从 HBM 读取 Q,K，将 N*N 得分写回 HBM，再读回做 Softmax，
#   将权重写回 HBM，再读回做 P@V。
#   Flash Attention 将 Q,K,V 的分块加载到 SRAM，在 SRAM 内计算注意力，
#   仅将最终输出写回 HBM。HBM 读取总量从 O(N^2) 降至 O(N)。
#
# 本模拟展示了使这一切成为可能的算法（分块 + 在线 Softmax）。
# 它不展示加速效果，加速来自 GPU 内存层级。
#
# === 在线 Softmax：核心洞察 ===
#
# 标准 Softmax 需要所有得分来计算分母：
#   softmax(x_i) = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))
#
# 在线 Softmax 分块处理得分，维护运行时统计量：
#   m = 运行最大值（用于数值稳定性）
#   l = exp(score - m) 的运行求和（Softmax 分母）
#
# 当新块到来，带有局部最大值 m_new 时：
#   1. m_combined = max(m_old, m_new)
#   2. 重缩放旧求和：    l_old' = l_old * exp(m_old - m_combined)
#   3. 计算新块：        l_new  = sum(exp(scores - m_combined))
#   4. l_combined = l_old' + l_new
#   5. 重缩放旧输出：    O' = O * (l_old / l_combined) * exp(m_old - m_combined)
#      （将最大值和分母的重缩放合并为一步）
#   6. 添加新贡献：      O' += (1/l_combined) * exp(scores - m_combined) @ V_block
#
# 处理完所有块后，O 持有与标准注意力完全相同的结果。
# 数学证明：重缩放链可以化简——每一步，所有先前贡献都乘以相同的修正因子，
# 保持 exp(score_i) 与所有已处理块的总和之间的比率。

def flash_attention(
    q: list[list[float]], k: list[list[float]], v: list[list[float]],
    block_size: int,
) -> tuple[list[list[float]], int]:
    """Flash Attention：无需实例化 N*N 矩阵即可计算精确注意力。

    以 block_size 大小的分块处理 Q、K、V。对每个查询块，遍历所有键/值块，
    使用在线 Softmax 累积输出以维持正确的归一化，而不存储所有得分。

    峰值内存：block_size * block_size 个浮点数（每次一个得分分块）。
    与标准注意力的 N*N 对比。

    返回 (output, peak_memory_floats)。"""
    n = len(q)
    d = len(q[0])
    scale = 1.0 / math.sqrt(d)

    # 每个查询的运行统计量。每个查询行有独立的 max 和 sum，因为
    # Softmax 对每行独立应用（每个查询独立关注）。
    output = [[0.0] * d for _ in range(n)]
    row_max = [float("-inf")] * n   # m_i：查询 i 的得分运行最大值
    row_sum = [0.0] * n             # l_i：查询 i 的 exp(score - m_i) 运行求和

    peak_memory = 0

    # 外层循环：遍历查询块
    for q_start in range(0, n, block_size):
        q_end = min(q_start + block_size, n)
        q_block = q[q_start:q_end]
        bq = q_end - q_start  # 实际块大小（在边界处可能更小）

        # 内层循环：对每个查询块，扫描所有键/值块。
        # 这就是"分块"——同一时间只存在一个 bq * bk 的得分分块。
        for k_start in range(0, n, block_size):
            k_end = min(k_start + block_size, n)
            k_block = k[k_start:k_end]
            v_block = v[k_start:k_end]
            bk = k_end - k_start

            # 跟踪模拟内存：得分分块是最大的临时对象
            peak_memory = max(peak_memory, bq * bk)

            # 步骤 1：计算部分得分 S_ij = Q_block @ K_block^T / sqrt(d)
            # 这是一个 bq * bk 矩阵——不是 N*N。
            scores_tile: list[list[float]] = []
            for qi in range(bq):
                row: list[float] = []
                for ki in range(bk):
                    dot = sum(q_block[qi][c] * k_block[ki][c] for c in range(d))
                    row.append(dot * scale)
                scores_tile.append(row)

            # 步骤 2：对此块中的每个查询行，应用在线 Softmax 更新
            for qi in range(bq):
                global_i = q_start + qi  # 完整输出中的索引

                # 此分块行的局部最大值
                #   m_ij = max(S_ij[qi, :])
                m_tile = max(scores_tile[qi])

                # 组合最大值：运行最大值与此分块最大值的较大者
                #   m_new = max(m_old, m_tile)
                m_old = row_max[global_i]
                m_new = max(m_old, m_tile)

                # 旧累加器的重缩放因子：
                #   当最大值增大时，所有先前 exp() 值都是相对于旧最大值计算的。
                #   乘以 exp(m_old - m_new) 将它们修正为相对于新最大值。
                #   exp(score - m_old) * exp(m_old - m_new) = exp(score - m_new)
                if m_old == float("-inf"):
                    # 此查询的第一个块——没有先前累加器需要重缩放
                    old_scale = 0.0
                else:
                    old_scale = math.exp(m_old - m_new)

                # 计算此分块行中每个得分的 exp(score - m_new)
                #   P_ij[qi, ki] = exp(S_ij[qi, ki] - m_new)
                exp_scores = [math.exp(s - m_new) for s in scores_tile[qi]]

                # 新指数化得分之和：对分母的贡献
                new_sum = sum(exp_scores)

                # 更新运行分母：
                #   l_new = l_old * exp(m_old - m_new) + sum(exp(scores - m_new))
                l_old = row_sum[global_i]
                l_new = l_old * old_scale + new_sum

                # 更新输出累加器：
                #   O_i = O_i * (l_old * old_scale / l_new) + (1/l_new) * P_ij @ V_block
                #
                # 第一项重缩放先前输出（修正新最大值并按更新后的分母重新加权）。
                # 第二项添加此分块的加权贡献，已归一化。
                if l_new > 0.0:
                    # 重缩放先前累加器
                    rescale = (l_old * old_scale) / l_new
                    for c in range(d):
                        output[global_i][c] *= rescale

                    # 添加新贡献：(1/l_new) * sum_ki(exp_scores[ki] * V[ki, c])
                    inv_l = 1.0 / l_new
                    for ki in range(bk):
                        w = exp_scores[ki] * inv_l
                        for c in range(d):
                            output[global_i][c] += w * v_block[ki][c]

                # 更新运行统计量
                row_max[global_i] = m_new
                row_sum[global_i] = l_new

    # 无需最终归一化——输出在每一步都已正确归一化，因为我们逐步除以 l（运行分母）。
    # 这与某些将归一化推迟到最后的实现不同；这里输出在每次内层迭代后
    # 始终是"到目前为止完全归一化的"。

    return output, peak_memory


# === 验证 ===

def verify(
    n: int, d: int, block_size: int, tolerance: float = 1e-6
) -> tuple[bool, float, int, int]:
    """用相同输入运行标准注意力和 Flash Attention，检查输出是否匹配。

    返回 (passed, max_diff, standard_memory, flash_memory)。"""
    q = rand_matrix(n, d)
    k = rand_matrix(n, d)
    v = rand_matrix(n, d)

    out_std, mem_std = standard_attention(q, k, v)
    out_flash, mem_flash = flash_attention(q, k, v, block_size)

    diff = max_abs_diff(out_std, out_flash)
    passed = diff < tolerance
    return passed, diff, mem_std, mem_flash


# === 内存分析 ===
# 标准注意力：峰值内存 = N^2（完整得分矩阵）。
# Flash Attention：峰值内存 = B^2（一个得分分块），与 N 无关。
#
# 在 GPU 实践中，Flash Attention 还将 HBM I/O 从 O(N^2 * d) 降至
# O(N * d^2 / SRAM_size)，但这是关于内存层级的 I/O 复杂度论证——
# 无法在纯 Python 中模拟。

def format_int(n: int) -> str:
    """带逗号分隔符格式化整数。"""
    return f"{n:,}"


def print_memory_table(seq_lens: list[int], block_sizes: list[int]) -> None:
    """打印各配置下标准注意力与 Flash Attention 峰值内存的对比。"""
    # 构建表头
    header = f"{'Seq Length (N)':>14}   {'Standard (floats)':>18}"
    for b in block_sizes:
        header += f"   {'Flash B=' + str(b):>12}"
    print(header)

    separator = "\u2500" * 14 + "   " + "\u2500" * 18
    for _ in block_sizes:
        separator += "   " + "\u2500" * 12
    print(separator)

    for n in seq_lens:
        std_mem = n * n
        row = f"{n:>14}   {format_int(std_mem):>18}"
        for b in block_sizes:
            flash_mem = b * b
            row += f"   {format_int(flash_mem):>12}"
        print(row)


def print_block_effect_table(n: int, d: int, block_sizes: list[int]) -> None:
    """展示块大小如何影响内存和分块数量。"""
    header = f"{'Block Size':>10}   {'Memory (floats)':>15}   {'Num Tiles':>9}"
    print(header)
    separator = "\u2500" * 10 + "   " + "\u2500" * 15 + "   " + "\u2500" * 9
    print(separator)

    for b in block_sizes:
        mem = b * b
        # 分块数量：ceil(N/B) 个查询块 * ceil(N/B) 个键块
        num_q_blocks = math.ceil(n / b)
        num_k_blocks = math.ceil(n / b)
        num_tiles = num_q_blocks * num_k_blocks
        print(f"{b:>10}   {format_int(mem):>15}   {num_tiles:>9}")


# === 主程序 ===

if __name__ == "__main__":
    print("=== Flash Attention：算法模拟 ===\n")

    # 提示：立即明确模拟与优化的区别
    print("提示：这是算法模拟，不是性能基准测试。")
    print("纯 Python 在此比标准注意力更慢。重点是展示 Flash Attention 做了什么")
    print("（分块计算、在线 Softmax），而非实现加速。")
    print("在 GPU 上，加速来自将分块保持在 SRAM（快，小）中，而非")
    print("从 HBM（大，慢）读写 N*N 矩阵。\n")

    # --- 验证 ---
    print("--- 验证 ---")
    all_passed = True

    for n, block_size in VERIFY_CONFIGS:
        print(f"\n配置：N={n}, d={D_HEAD}, block_size={block_size}")
        t0 = time.time()
        passed, diff, mem_std, mem_flash = verify(n, D_HEAD, block_size)
        elapsed = time.time() - t0

        print(f"  标准注意力：已计算（峰值内存：{format_int(mem_std)} 个浮点数）")
        print(f"  Flash Attention：已计算（峰值内存：{format_int(mem_flash)} 个浮点数）")
        print(f"  最大元素差异：{diff:.2e}")
        print(f"  耗时：{elapsed*1000:.1f} ms")

        if passed:
            print(f"  通过：输出在 1e-6 容差内匹配")
        else:
            print(f"  失败：输出偏差超过 1e-6 容差")
            all_passed = False

    print(f"\n总体结果：{'所有配置均通过' if all_passed else '部分配置失败'}")

    # --- 内存对比 ---
    # 此表是核心结果：标准注意力内存按 O(N^2) 增长，
    # 而 Flash Attention 内存保持 O(B^2)，与序列长度无关。
    print("\n--- 内存对比 ---")
    print("得分矩阵（标准）与单个分块（Flash）分配的峰值浮点数：\n")
    print_memory_table(MEMORY_SEQ_LENS, MEMORY_BLOCK_SIZES)

    print(f"\n标准注意力内存按 O(N^2) 增长——N 翻倍则内存变为 4 倍。")
    print(f"Flash Attention 内存为 O(B^2)，与序列长度 N 无关。")
    print(f"在 N=128K、B=128 时，标准方式需要 160 亿个浮点数；Flash 只需 16,384 个。")

    # --- 块大小效果 ---
    # 更小的块 = 更少内存但更多分块（更多循环迭代）。
    # 在 GPU 上，更小的块意味着更多 SRAM 加载——有一个甜蜜点，
    # 在这里块大小恰好填满 SRAM 而不浪费容量。
    print(f"\n--- 块大小效果 ---")
    print(f"N={BLOCK_EFFECT_N}, d={D_HEAD} 时：\n")
    print_block_effect_table(BLOCK_EFFECT_N, D_HEAD, BLOCK_EFFECT_SIZES)

    print(f"\n更小的块使用更少内存，但需要更多分块（迭代次数）。")
    print(f"在 GPU 上，最优块大小应填满 SRAM：A100 有 192KB SRAM，")
    print(f"float16 下 d=128 时可容纳 B~128。纯 Python 没有 SRAM，")
    print(f"因此块大小仅影响此处的迭代次数。")

    # 提示：无运行时基准测试部分。Flash Attention 的加速来自 GPU 内存层级
    #（SRAM vs HBM），而非减少 FLOPs。在纯 Python 中，解释器逐操作开销占主导，
    # 使 Flash 比标准方式更慢。在 GPU 上，Flash Attention 快 2-4 倍，因为它将
    # HBM 读取从 O(N^2) 降至 O(N)。上方的内存对比表是此处有意义的结果。
