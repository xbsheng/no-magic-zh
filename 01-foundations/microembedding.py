"""
语义如何变成几何 —— 训练向量使得距离等于相似度，
仅使用字符 n-gram 和对比损失。
"""
# 对比嵌入学习（InfoNCE 损失）将稀疏的高维字符 n-gram 特征转换为稠密的低维向量，
# 其中余弦相似度反映语义相似度。灵感来自 SimCLR 和 sentence-transformers，
# 但简化为线性投影，去除了深度网络机制。

from __future__ import annotations

import math
import os
import random
import urllib.request
from collections import Counter

random.seed(42)


# === 常量 ===

EMBEDDING_DIM = 32  # 目标嵌入维度（稀疏 n-gram → 稠密向量）
LEARNING_RATE = 0.05  # SGD 学习率（Adam 在此处增加开销但收益不大）
TEMPERATURE = 0.1  # InfoNCE 温度：越低 = 相似度分布越尖锐
NUM_EPOCHS = 30  # 足以看到正样本对/随机对之间的明显分离
BATCH_SIZE = 64
MAX_VOCAB = 500  # 将 n-gram 词表限制为最高频条目以提高速度
TRAIN_SIZE = 5000  # 用于训练的名字子集（完整集 32K —— 演示太慢）

DATA_URL = "https://raw.githubusercontent.com/karpathy/makemore/master/names.txt"
DATA_FILE = "names.txt"

# 提示：生产级嵌入模型（sentence-transformers、CLIP）使用 12 层以上的深度
# Transformer 编码器。此线性投影展示了对比学习的核心机制，
# 去除了架构复杂性。


# === 数据加载 ===

def load_data(url: str, filename: str) -> list[str]:
    """如果未缓存则下载数据集，返回名字列表。"""
    if not os.path.exists(filename):
        print(f"正在下载 {filename}...")
        urllib.request.urlretrieve(url, filename)
    with open(filename, "r") as f:
        return [line.strip().lower() for line in f if line.strip()]


# === 特征提取 ===

def extract_ngrams(text: str) -> list[str]:
    """从文本中提取字符 bigram 和 trigram。

    为什么使用 n-gram：它们比单个字符更能捕捉局部语音模式。
    "anna" 和 "anne" 共享 bigram "an"、"nn" 和 trigram "ann"，
    因此即使它们相差一个字符，其 n-gram 向量也会有很高的重叠度。
    这就是 n-gram 对发音相似性敏感的原因。
    """
    # 用边界标记填充以捕捉起始/结束模式
    padded = f"^{text}$"
    bigrams = [padded[i:i+2] for i in range(len(padded) - 1)]
    trigrams = [padded[i:i+3] for i in range(len(padded) - 2)]
    return bigrams + trigrams


def build_ngram_vocab(names: list[str], max_vocab: int) -> dict[str, int]:
    """构建将最高频 n-gram 映射到索引的词表。

    限制词表大小有两个目的：(1) 性能 —— 梯度循环的复杂度为
    O(non_zero_ngrams * embedding_dim)，(2) 质量 —— 仅出现一两次的
    稀有 n-gram 只会增加噪声而学不到有用的模式。
    """
    counts: Counter[str] = Counter()
    for name in names:
        counts.update(extract_ngrams(name))

    # 保留频率最高的 max_vocab 个 n-gram
    most_common = counts.most_common(max_vocab)
    return {ngram: idx for idx, (ngram, _) in enumerate(most_common)}


def encode_ngrams_sparse(text: str, vocab: dict[str, int]) -> dict[int, float]:
    """将文本转换为稀疏 n-gram 计数字典（索引 → 计数）。

    仅返回非零条目。这对性能至关重要：名字有约 10-15 个 n-gram，
    而词表有 500 个条目，因此稀疏表示在梯度和编码器循环中跳过了 97%
    的计算。
    """
    sparse: dict[int, float] = {}
    for ngram in extract_ngrams(text):
        if ngram in vocab:
            idx = vocab[ngram]
            sparse[idx] = sparse.get(idx, 0.0) + 1.0
    return sparse


# === 数据增强 ===

def augment(name: str) -> str:
    """通过随机字符删除或交换创建正样本对。

    为什么需要增强：迫使编码器学习对小变化的不变性。
    如果 "anna" 和 "ana" 映射到相似的嵌入，模型就学会了字符删除
    保持身份 —— 这就是对比学习的原则：相似输入应有相似表示。
    """
    if len(name) <= 2:
        return name  # 太短，无法安全增强

    if random.random() < 0.5:
        # 删除一个随机字符
        idx = random.randint(0, len(name) - 1)
        return name[:idx] + name[idx + 1:]
    else:
        # 交换两个相邻字符
        idx = random.randint(0, len(name) - 2)
        chars = list(name)
        chars[idx], chars[idx + 1] = chars[idx + 1], chars[idx]
        return "".join(chars)


# === 编码器 ===

def l2_normalize(vec: list[float]) -> list[float]:
    """将向量归一化为单位长度。

    为什么进行 L2 归一化：将嵌入约束在单位超球面上。归一化后，
    余弦相似度 = 点积，简化了数学运算，并使嵌入空间各向同性
    （所有方向具有相等的方差）。这是对比学习（SimCLR、CLIP）的标准做法。
    """
    norm = math.sqrt(sum(x * x for x in vec))
    if norm < 1e-10:
        return vec
    return [x / norm for x in vec]


def encode_sparse_raw(
    sparse_ngrams: dict[int, float], W: list[list[float]]
) -> list[float]:
    """将稀疏 n-gram 特征投影到嵌入空间，不进行归一化。

    数学：z = W @ x（原始的、未归一化的嵌入）
    用于训练中需要通过归一化进行反向传播的场景。
    """
    embedding = [0.0] * len(W)
    for i in range(len(W)):
        total = 0.0
        for j, count in sparse_ngrams.items():
            total += W[i][j] * count
        embedding[i] = total
    return embedding


def encode_sparse(
    sparse_ngrams: dict[int, float], W: list[list[float]]
) -> list[float]:
    """将稀疏 n-gram 特征投影到嵌入空间并归一化。

    数学：emb = normalize(W @ x)
    稀疏版本：仅对 x 中的非零条目求和，即 10-15 个 n-gram
    而非完整的 500 条目词表。
    """
    return l2_normalize(encode_sparse_raw(sparse_ngrams, W))


def grad_through_norm(
    raw_emb: list[float], grad_normalized: list[float]
) -> list[float]:
    """通过 L2 归一化反向传播梯度。

    若 z = raw_emb 且 e = z/||z||（归一化嵌入），则：
    d(L)/d(z_i) = (g_i - e_i * dot(g, e)) / ||z||

    归一化的雅可比矩阵投影掉梯度的径向分量，仅保留单位球面上的
    切线方向。如果没有这个投影，梯度会将所有嵌入推向同一径向方向，
    导致"表示坍缩" —— 对比学习中最常见的失败模式。
    """
    norm = math.sqrt(sum(x * x for x in raw_emb))
    if norm < 1e-10:
        return list(grad_normalized)
    e = [x / norm for x in raw_emb]
    g_dot_e = sum(g * ei for g, ei in zip(grad_normalized, e))
    return [(g - ei * g_dot_e) / norm for g, ei in zip(grad_normalized, e)]


# === 相似度 ===

def cosine_similarity(a: list[float], b: list[float]) -> float:
    """计算两个 L2 归一化向量之间的余弦相似度。

    由于向量已 L2 归一化，余弦相似度 = 点积。
    范围：[-1, 1]，其中 1 = 方向相同，-1 = 方向相反，0 = 正交。
    """
    return sum(a[i] * b[i] for i in range(len(a)))


# === InfoNCE 损失 ===

def infonce_loss_and_grads(
    anchor_embs: list[list[float]],
    positive_embs: list[list[float]],
    temperature: float,
) -> tuple[float, list[list[float]], list[list[float]]]:
    """计算 InfoNCE（NT-Xent）损失和嵌入空间梯度。

    对于批次中每个（锚点，正样本）对，损失鼓励与正样本的高相似度
    和与所有负样本（批次中的其他样本）的低相似度。

    数学（对于锚点 i）：
    sim_pos = cos(anchor_i, positive_i) / tau
    sim_neg_j = cos(anchor_i, anchor_j) / tau，j != i
    loss_i = -log(exp(sim_pos) / (exp(sim_pos) + sum_j exp(sim_neg_j)))

    为什么需要温度：控制相似度分布的尖锐程度。低 tau（如 0.1）使损失
    关注困难负样本。tau=0.1 是 SimCLR 的标准设置。

    返回：(avg_loss, anchor_grads, positive_grads)
    """
    bs = len(anchor_embs)
    total_loss = 0.0

    anchor_grads = [[0.0] * EMBEDDING_DIM for _ in range(bs)]
    positive_grads = [[0.0] * EMBEDDING_DIM for _ in range(bs)]

    for i in range(bs):
        # 与正样本对的相似度
        sim_pos = cosine_similarity(anchor_embs[i], positive_embs[i]) / temperature

        # 与所有负样本（批次中其他锚点）的相似度
        sim_negs = []
        for j in range(bs):
            if j != i:
                sim_negs.append(
                    cosine_similarity(anchor_embs[i], anchor_embs[j]) / temperature
                )

        # Log-sum-exp 技巧保证数值稳定性（exp 前减去最大值）
        max_sim = max([sim_pos] + sim_negs)
        exp_pos = math.exp(sim_pos - max_sim)
        exp_negs = [math.exp(s - max_sim) for s in sim_negs]
        denom = exp_pos + sum(exp_negs)

        # 损失：正样本对的 -log(softmax 概率)
        total_loss += -math.log(max(exp_pos / denom, 1e-10))

        # 损失对锚点嵌入的梯度：
        # d(loss)/d(anchor_i) = (1/tau) * (sum_j p_j * anchor_j - positive_i)
        # 其中 p_j = exp(sim_neg_j) / denom 是 softmax 概率

        # 正样本贡献：推动锚点靠近正样本
        p_pos = exp_pos / denom
        for d in range(EMBEDDING_DIM):
            anchor_grads[i][d] += (p_pos - 1.0) / temperature * positive_embs[i][d]
            positive_grads[i][d] += (p_pos - 1.0) / temperature * anchor_embs[i][d]

        # 负样本贡献：推动锚点远离负样本
        neg_idx = 0
        for j in range(bs):
            if j == i:
                continue
            p_neg = exp_negs[neg_idx] / denom
            for d in range(EMBEDDING_DIM):
                anchor_grads[i][d] += p_neg / temperature * anchor_embs[j][d]
            neg_idx += 1

    return total_loss / bs, anchor_grads, positive_grads


# === 训练 ===

def train(
    names: list[str],
    vocab: dict[str, int],
    W: list[list[float]],
    num_epochs: int,
    batch_size: int,
    learning_rate: float,
) -> None:
    """使用 SGD 训练嵌入模型。

    提示：生产系统使用带学习率预热的 Adam。SGD 在此足够，
    因为模型是单层线性层 —— 没有深度导致的跨层梯度尺度问题。
    """
    vocab_size = len(vocab)

    for epoch in range(num_epochs):
        epoch_names = names[:]
        random.shuffle(epoch_names)

        epoch_loss = 0.0
        num_batches = 0

        for batch_start in range(0, len(epoch_names), batch_size):
            batch = epoch_names[batch_start:batch_start + batch_size]
            if len(batch) < 2:
                continue

            # 编码锚点和正样本（稀疏 n-gram → 稠密嵌入）
            # 同时存储原始（归一化前）和归一化嵌入：
            # 反向传播中归一化的雅可比矩阵需要原始嵌入
            anchor_sparse = []
            positive_sparse = []
            anchor_raw = []
            positive_raw = []
            anchor_embs = []
            positive_embs = []

            for name in batch:
                a_sp = encode_ngrams_sparse(name, vocab)
                anchor_sparse.append(a_sp)
                a_raw = encode_sparse_raw(a_sp, W)
                anchor_raw.append(a_raw)
                anchor_embs.append(l2_normalize(a_raw))

                p_sp = encode_ngrams_sparse(augment(name), vocab)
                positive_sparse.append(p_sp)
                p_raw = encode_sparse_raw(p_sp, W)
                positive_raw.append(p_raw)
                positive_embs.append(l2_normalize(p_raw))

            # 计算损失和相对于归一化嵌入的梯度
            loss, a_grads, p_grads = infonce_loss_and_grads(
                anchor_embs, positive_embs, TEMPERATURE
            )
            epoch_loss += loss
            num_batches += 1

            # 使用稀疏计算反向传播梯度到 W。
            # 链式法则：d(L)/d(W) = d(L)/d(emb_norm) * d(emb_norm)/d(emb_raw) * d(emb_raw)/d(W)
            # 归一化雅可比矩阵（中间项）投影掉径向梯度分量，
            # 防止表示坍缩。
            grad_W = [[0.0] * vocab_size for _ in range(EMBEDDING_DIM)]

            for b_idx in range(len(batch)):
                # 通过归一化雅可比矩阵变换梯度
                a_grad_raw = grad_through_norm(anchor_raw[b_idx], a_grads[b_idx])
                p_grad_raw = grad_through_norm(positive_raw[b_idx], p_grads[b_idx])

                for j, count in anchor_sparse[b_idx].items():
                    for i in range(EMBEDDING_DIM):
                        grad_W[i][j] += a_grad_raw[i] * count

                for j, count in positive_sparse[b_idx].items():
                    for i in range(EMBEDDING_DIM):
                        grad_W[i][j] += p_grad_raw[i] * count

            # SGD 更新（仅更新梯度非零的条目）
            scale = learning_rate / len(batch)
            for i in range(EMBEDDING_DIM):
                for j in range(vocab_size):
                    if grad_W[i][j] != 0.0:
                        W[i][j] -= scale * grad_W[i][j]

        avg_loss = epoch_loss / max(num_batches, 1)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  轮次 {epoch + 1:>3}/{num_epochs} 损失={avg_loss:.4f}")


# === 推理 ===

def find_nearest_neighbors(
    query: str,
    candidates: list[str],
    vocab: dict[str, int],
    W: list[list[float]],
    k: int = 5,
) -> list[tuple[str, float]]:
    """在嵌入空间中通过余弦相似度找到 k 个最近邻。"""
    q_emb = encode_sparse(encode_ngrams_sparse(query, vocab), W)

    similarities = []
    for candidate in candidates:
        if candidate == query:
            continue
        c_emb = encode_sparse(encode_ngrams_sparse(candidate, vocab), W)
        sim = cosine_similarity(q_emb, c_emb)
        similarities.append((candidate, sim))

    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:k]


# === 主程序 ===

if __name__ == "__main__":
    # 加载数据
    all_names = load_data(DATA_URL, DATA_FILE)
    print(f"已加载 {len(all_names):,} 个名字")

    # 使用训练子集以提高速度；保留所有名字用于最近邻搜索
    train_names = all_names[:TRAIN_SIZE]
    print(f"使用 {len(train_names):,} 个名字进行训练\n")

    # 从训练集构建 n-gram 词表（限制为 MAX_VOCAB）
    print("正在构建 n-gram 词表...")
    vocab = build_ngram_vocab(train_names, MAX_VOCAB)
    print(f"词表：{len(vocab)} 个 n-gram（最高频的 {MAX_VOCAB} 个）\n")

    # 初始化投影矩阵 W：[embedding_dim × vocab_size]
    W = [
        [random.gauss(0, 0.01) for _ in range(len(vocab))]
        for _ in range(EMBEDDING_DIM)
    ]
    num_params = EMBEDDING_DIM * len(vocab)
    print(f"模型：线性投影（{EMBEDDING_DIM} x {len(vocab)} = {num_params:,} 参数）\n")

    # 训练
    print(f"训练中（轮次={NUM_EPOCHS}，批大小={BATCH_SIZE}，温度={TEMPERATURE}）...")
    train(train_names, vocab, W, NUM_EPOCHS, BATCH_SIZE, LEARNING_RATE)
    print()

    # === 评估 ===

    # 正样本对：发音相似的名字（应有高相似度）
    positive_pairs = [
        ("anna", "anne"), ("john", "jon"), ("elizabeth", "elisabeth"),
        ("michael", "michelle"), ("alexander", "alexandra"),
    ]

    # 随机对：不相似的名字（应有低相似度）
    random_pairs = [
        ("anna", "zachary"), ("john", "penelope"), ("elizabeth", "bob"),
        ("michael", "quinn"), ("alexander", "ivy"),
    ]

    print("正样本对（应该相似）：")
    pos_sims = []
    for name1, name2 in positive_pairs:
        e1 = encode_sparse(encode_ngrams_sparse(name1, vocab), W)
        e2 = encode_sparse(encode_ngrams_sparse(name2, vocab), W)
        sim = cosine_similarity(e1, e2)
        pos_sims.append(sim)
        print(f"  {name1:<12} <-> {name2:<12} 相似度={sim:>6.3f}")

    print("\n随机对（应该不相似）：")
    rand_sims = []
    for name1, name2 in random_pairs:
        e1 = encode_sparse(encode_ngrams_sparse(name1, vocab), W)
        e2 = encode_sparse(encode_ngrams_sparse(name2, vocab), W)
        sim = cosine_similarity(e1, e2)
        rand_sims.append(sim)
        print(f"  {name1:<12} <-> {name2:<12} 相似度={sim:>6.3f}")

    avg_pos = sum(pos_sims) / len(pos_sims)
    avg_rand = sum(rand_sims) / len(rand_sims)
    print(f"\n正样本对平均相似度：{avg_pos:.3f}")
    print(f"随机对平均相似度：{avg_rand:.3f}")

    # 最近邻检索演示
    # 在更大的池中搜索以获得更有趣的结果
    search_pool = all_names[:10000]
    query_names = ["anna", "john", "elizabeth", "michael"]
    print("\n最近邻检索：")
    for query in query_names:
        neighbors = find_nearest_neighbors(query, search_pool, vocab, W, k=5)
        neighbor_str = ", ".join(f"{n} ({s:.2f})" for n, s in neighbors)
        print(f"  {query:<12} -> {neighbor_str}")
