"""
文本如何变成数字 —— 隐藏在每个大语言模型中的压缩算法。
字节对编码（Byte-Pair Encoding）通过迭代合并最高频的相邻 Token（词元）对来学习词表，
然后按优先级顺序重放这些合并来编码新文本。
"""
# 参考文献：Philip Gage, "A New Algorithm for Data Compression" (1994).
# GPT-2 的字节级 BPE 变体（Radford et al., 2019）从原始字节开始
# 而非从字符开始 —— 这里实现的就是这个版本。

from __future__ import annotations

import os
import random
import urllib.request
from collections import Counter

random.seed(42)  # 仓库惯例；BPE 本身是完全确定性的


# === 常量 ===

NUM_MERGES = 256  # 最终词表 = 256 个字节 Token + 256 次合并 = 512 个 Token。
# 提示：生产级分词器（Tokenizer）（GPT-2、GPT-4）使用 50K+ 次合并，
# 在数百 GB 数据上训练。在 18KB 上进行 256 次合并是玩具级别的，但算法完全相同。

DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"


# === 数据加载 ===

def load_data(url: str, filename: str) -> bytes:
    """如果未缓存则下载数据集，返回原始字节。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)
    with open(filename, "rb") as f:
        return f.read()


# === BPE 训练 ===

def get_pair_counts(token_ids: list[int]) -> Counter:
    """统计每个相邻 Token 对的频率。

    对于序列 s = [s_0, s_1, ..., s_n]，我们统计所有 (s_i, s_{i+1}) 对。
    例如：[a, b, c, b, c] -> {(a,b): 1, (b,c): 2, (c,b): 1}。
    这是 BPE 用来决定下一步合并什么的核心统计量。
    """
    # zip(ids, ids[1:]) 将每个元素与其右邻元素配对 —— O(n)。
    return Counter(zip(token_ids, token_ids[1:]))


def apply_merge(token_ids: list[int], pair: tuple[int, int], new_id: int) -> list[int]:
    """在单次从左到右的扫描中，将 `pair` 的每次出现替换为 `new_id`。

    重叠对从左到右解析：在 [a, a, a] 中合并 (a,a) 产生 [new, a]，
    而非 [a, new]。这符合标准 BPE 惯例，确保无论对的重叠模式如何，
    合并操作都是确定性的。
    """
    # 提示：此 O(n) 扫描每次合并运行一次，对 M 次合并总训练成本为 O(n * M)。
    # 生产级实现（SentencePiece、tiktoken）使用优先队列实现 O(n log n) 总成本，
    # 但输出完全相同。
    merged = []
    i = 0
    while i < len(token_ids):
        if i < len(token_ids) - 1 and (token_ids[i], token_ids[i + 1]) == pair:
            merged.append(new_id)
            i += 2  # 消耗了对中的两个 Token
        else:
            merged.append(token_ids[i])
            i += 1
    return merged


def train_bpe(
    token_ids: list[int], num_merges: int
) -> list[tuple[tuple[int, int], int]]:
    """通过贪心合并最频繁的相邻对来学习 BPE 合并规则。

    每次合并吸收语料库中最冗余的单个对 —— 一个贪心压缩步骤，
    能自然发现形态学单元（"an" + "a"、"el" + "la"），而无需任何语言学规则。
    合并表按优先级排序：合并 0 在原始语料库中最频繁，合并 1 在合并 0 之后
    最频繁，依此类推。此排序对编码至关重要。

    返回：有序的 (pair, new_id) 元组列表，其中 new_id = 256 + merge_index。
    """
    ids = list(token_ids)  # 在副本上操作
    merges: list[tuple[tuple[int, int], int]] = []

    for i in range(num_merges):
        counts = get_pair_counts(ids)
        if not counts:
            # 整个语料库已折叠为单个 Token（或为空）。实践中很少见，
            # 但正确处理：没有更多的对意味着没有更多的合并。
            break

        # 频率最高的对将被下一个合并。
        pair = max(counts, key=counts.get)  # type: ignore[arg-type]
        new_id = 256 + i  # 字节 ID 0-255 保留；合并从 256 开始

        ids = apply_merge(ids, pair, new_id)
        merges.append((pair, new_id))

        if (i + 1) % 32 == 0 or i == 0:
            a, b = pair
            print(
                f"  合并 {i + 1:>3}/{num_merges}: "
                f"({a:>3}, {b:>3}) -> {new_id:>3} "
                f"频率={counts[pair]:>5} 语料库长度={len(ids)}"
            )

    return merges


# === 编码与解码 ===

def build_vocab(merges: list[tuple[tuple[int, int], int]]) -> dict[int, bytes]:
    """构建 Token ID -> 字节的查找表。

    基础词表：256 个条目，将每个字节值映射到其单字节字符串。
    每次合并扩展该表：vocab[new_id] = vocab[a] + vocab[b]。
    这种递归扩展意味着解码仅需查表 —— 无需重放合并，
    且往返正确性由构造保证。
    """
    vocab: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
    for (a, b), new_id in merges:
        vocab[new_id] = vocab[a] + vocab[b]
    return vocab


def encode(text: str, merges: list[tuple[tuple[int, int], int]]) -> list[int]:
    """通过按优先级顺序重放合并，将字符串编码为 BPE Token ID。

    关键点：合并按学习时的顺序（优先级顺序）应用，
    而非通过对新文本重新统计频率。优先级顺序确保确定性分词 ——
    相同字符串总是产生相同的 Token 序列，与分词器在什么文本上训练无关。
    重新统计频率会使输出依赖于输入批次，
    破坏了分词是输入字符串纯函数的约定。
    """
    # 提示：此 O(n * M) 朴素编码检查每个合并是否匹配整个序列。
    # 生产级分词器（tiktoken、HuggingFace）使用字典树结构实现 O(n) 编码，
    # 但输出完全相同。
    token_ids = list(text.encode("utf-8"))
    for pair, new_id in merges:
        token_ids = apply_merge(token_ids, pair, new_id)
    return token_ids


def decode(token_ids: list[int], vocab: dict[int, bytes]) -> str:
    """通过字节查找和 UTF-8 解码，将 Token ID 解码回字符串。

    每个 Token 通过词表映射到确定的字节序列，因此
    对于任何有效的 UTF-8 输入，decode(encode(text)) == text 是有保证的。
    解码设计上非常简单 —— 所有复杂性都在编码端。
    """
    raw_bytes = b"".join(vocab[tid] for tid in token_ids)
    return raw_bytes.decode("utf-8")


# === 推理演示 ===

if __name__ == "__main__":
    # -- 加载和准备数据 --
    raw = load_data(DATA_URL, DATA_FILE)
    corpus_ids = list(raw)

    # 从原始字节开始意味着每种可能的输入都可以表示 ——
    # 不存在"未知 Token"问题。这是字节级 BPE 的关键洞察：
    # 基础词表覆盖了所有 Unicode（通过 UTF-8 字节序列），
    # 而无需为每种书写系统维护字符级词表。
    print(f"语料库：{len(raw):,} 字节，基础词表：256 个字节 Token")
    print(f"训练 {NUM_MERGES} 次合并（最终词表：{256 + NUM_MERGES} 个 Token）\n")

    # -- 训练 --
    print("正在训练 BPE...")
    merges = train_bpe(corpus_ids, NUM_MERGES)
    vocab = build_vocab(merges)
    print(f"\n训练完成：学习了 {len(merges)} 次合并\n")

    # -- 往返测试 --
    # 在多样化输入上验证编码-解码一致性：常见名字、不常见名字、
    # 带连字符、带撇号、空字符串、单个字符。
    test_strings = ["Emma", "Xiomara", "Mary-Jane", "O'Brien", "", "Z"]
    print("往返测试：")
    all_pass = True
    for s in test_strings:
        encoded = encode(s, merges)
        decoded = decode(encoded, vocab)
        status = "通过" if decoded == s else "失败"
        if status == "失败":
            all_pass = False
        display = f'"{s}"' if s else '""'
        print(f"  [{status}] {display:<14} -> {len(encoded):>2} 个 Token -> {decoded!r}")
    print()

    # -- 压缩率 --
    # compression_ratio = len(original_bytes) / len(bpe_tokens)
    # 每个 BPE Token 平均表示 `ratio` 个字节。越高越好 ——
    # 意味着分词器发现了更多可压缩的结构。
    corpus_text = raw.decode("utf-8")
    corpus_encoded = encode(corpus_text, merges)
    ratio = len(raw) / len(corpus_encoded)
    print(
        f"压缩：{len(raw):,} 字节 -> {len(corpus_encoded):,} 个 Token "
        f"（比率：{ratio:.2f}x）\n"
    )

    # -- 前 20 次合并 --
    print("前 20 次合并（最早 = 最高优先级）：")
    for i, ((a, b), new_id) in enumerate(merges[:20]):
        a_str = vocab[a].decode("utf-8", errors="replace")
        b_str = vocab[b].decode("utf-8", errors="replace")
        merged_str = vocab[new_id].decode("utf-8", errors="replace")
        print(f"  {i + 1:>2}. {a_str!r:>6} + {b_str!r:<6} -> {merged_str!r}")
    print()

    # -- 分词示例 --
    example = "Elizabeth"
    example_tokens = encode(example, merges)
    pieces = [vocab[tid].decode("utf-8", errors="replace") for tid in example_tokens]
    print(f'分词示例："{example}"')
    print(f"  字节：{list(example.encode('utf-8'))}")
    print(f"  Token：{example_tokens}")
    print(f"  片段：{pieces}")
