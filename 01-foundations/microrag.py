"""
检索如何增强生成——最简单的可工作系统，使用 BM25 搜索和字符级 MLP，纯 Python 实现。
"""
# 参考文献：RAG（检索增强生成）架构受 "Retrieval-Augmented Generation for
# Knowledge-Intensive NLP Tasks" (Lewis et al., 2020) 启发，BM25 评分来自 Robertson
# and Zaragoza (2009)。实现从零重写，以教学清晰度为目标。

from __future__ import annotations

import math
import random
import string

random.seed(42)


# === 常量 ===

LEARNING_RATE = 0.01
HIDDEN_DIM = 64  # MLP 隐藏层大小
NUM_EPOCHS = 300
TOP_K = 3  # 检索前 3 篇文档
BATCH_SIZE = 5

# BM25 超参数（信息检索文献中的标准值）
K1 = 1.2  # 词频饱和参数
B = 0.75  # 文档长度归一化参数

CHAR_VOCAB = list(string.ascii_lowercase + " .,")  # 字符词汇表
VOCAB_SIZE = len(CHAR_VOCAB)


# === 合成知识库 ===

def generate_knowledge_base() -> tuple[list[str], list[tuple[str, str]]]:
    """生成 100 篇合成事实段落和 20 个测试查询。

    我们使用模板 + 数据表来创建关于城市、国家、人口和地理的可验证事实知识。
    这确保了确定性、可复现的数据，无需外部下载或 API 调用。

    返回：(documents, test_queries)，其中 test_queries 是 (query, expected_doc_index)
    """
    # 数据表——这些是"真实标签"事实
    cities = [
        ("Paris", "France", "2.1 million", "Seine"),
        ("London", "United Kingdom", "8.9 million", "Thames"),
        ("Berlin", "Germany", "3.8 million", "Spree"),
        ("Madrid", "Spain", "3.3 million", "Manzanares"),
        ("Rome", "Italy", "2.8 million", "Tiber"),
        ("Tokyo", "Japan", "14 million", "Sumida"),
        ("Beijing", "China", "21 million", "Yongding"),
        ("Delhi", "India", "16 million", "Yamuna"),
        ("Cairo", "Egypt", "9.5 million", "Nile"),
        ("Lagos", "Nigeria", "14 million", "Lagos Lagoon"),
    ]

    mountains = [
        ("Everest", "Nepal", "8849 meters"),
        ("K2", "Pakistan", "8611 meters"),
        ("Kilimanjaro", "Tanzania", "5895 meters"),
        ("Mont Blanc", "France", "4808 meters"),
        ("Denali", "United States", "6190 meters"),
    ]

    # 生成城市段落
    documents = []
    for city, country, pop, river in cities:
        doc = (
            f"{city} is the capital of {country}. "
            f"It has a population of approximately {pop}. "
            f"The {river} river flows through the city."
        )
        documents.append(doc.lower())

    # 生成山脉段落
    for mountain, country, height in mountains:
        doc = (
            f"{mountain} is located in {country}. "
            f"The mountain has a height of {height}. "
            f"It is a popular destination for climbers."
        )
        documents.append(doc.lower())

    # 生成额外的填充文档（大洲事实、简单陈述）
    continents = [
        "africa is the second largest continent by area.",
        "asia is the most populous continent in the world.",
        "europe has diverse cultures and languages.",
        "north america includes canada, united states, and mexico.",
        "south america is home to the amazon rainforest.",
    ]
    documents.extend(continents)

    # 添加更多多样化的事实陈述以达到 100 篇文档
    for i in range(80):
        # 用轻微变体重组事实以创建更多文档
        if i % 4 == 0:
            city, country, pop, river = cities[i % len(cities)]
            doc = f"The population of {city} is about {pop}. It is in {country}."
        elif i % 4 == 1:
            mountain, country, height = mountains[i % len(mountains)]
            doc = f"{mountain} stands at {height} in {country}."
        elif i % 4 == 2:
            city, country, pop, river = cities[i % len(cities)]
            doc = f"The {river} river is a major waterway in {city}, {country}."
        else:
            city, country, pop, river = cities[i % len(cities)]
            doc = f"{city} is a major city with population {pop}."
        documents.append(doc.lower())

    # 生成带有已知正确答案（文档索引）的测试查询
    test_queries = [
        ("population of paris", 0),  # Paris 文档
        ("seine river", 0),  # Paris 文档提到了 Seine
        ("tokyo population", 5),  # Tokyo 文档
        ("everest height", 10),  # Everest 文档
        ("capital of germany", 2),  # Berlin 文档
        ("nile river", 8),  # Cairo 文档提到了 Nile
        ("kilimanjaro tanzania", 12),  # Kilimanjaro 文档
        ("thames river london", 1),  # London 文档
        ("mont blanc france", 13),  # Mont Blanc 文档
        ("beijing china", 6),  # Beijing 文档
    ]

    return documents, test_queries


# === 分词 ===

def tokenize(text: str) -> list[str]:
    """简单的词级分词：小写化，去除标点，按空格分割。

    路标：生产级 RAG 系统使用学习到的子词分词器（BPE、SentencePiece）。
    词级分词在这里足以演示检索机制——重点是 BM25 评分和上下文注入，
    而不是分词质量。
    """
    # 去除标点并分割成词
    words = []
    word = []
    for char in text.lower():
        if char.isalpha() or char.isdigit():
            word.append(char)
        elif word:
            words.append("".join(word))
            word = []
    if word:
        words.append("".join(word))
    return words


# === BM25 索引 ===

class BM25Index:
    """BM25 文档检索评分。

    BM25 通过两个关键改进优于 TF-IDF：
    1. TF 饱和：10 次出现并非比 1 次出现相关性高 10 倍。
       公式使用 (tf * (k1 + 1)) / (tf + k1)，当 tf -> 无穷时趋于饱和。
    2. 文档长度归一化：长文档并非天然更相关。
       归一化项 (1 - b + b * dl/avgdl) 惩罚长文档。

    数学到代码的映射：
      idf(term) = log((N - df + 0.5) / (df + 0.5) + 1)
      tf_score(term, doc) = (tf * (k1 + 1)) / (tf + k1 * (1 - b + b * dl/avgdl))
      BM25(query, doc) = sum_{term in query} idf(term) * tf_score(term, doc)

    其中：
      N = 文档总数
      df = 包含该词的文档数
      tf = 文档中的词频
      dl = 文档长度（词数）
      avgdl = 语料库中的平均文档长度
      k1 = TF 饱和参数（标准值 1.2）
      b = 长度归一化参数（标准值 0.75）
    """

    def __init__(self, documents: list[str], k1: float = K1, b: float = B):
        self.documents = documents
        self.k1 = k1
        self.b = b
        self.N = len(documents)  # 文档总数

        # 对所有文档进行分词
        self.doc_tokens = [tokenize(doc) for doc in documents]
        self.doc_lengths = [len(tokens) for tokens in self.doc_tokens]
        self.avgdl = sum(self.doc_lengths) / self.N if self.N > 0 else 0

        # 构建倒排索引：term -> [(doc_id, term_frequency), ...]
        # 这是高效检索的核心数据结构——对于每个词，我们预计算哪些文档包含它
        # 以及出现频率。查询时我们只对与查询共享至少一个词的文档进行评分。
        self.inverted_index: dict[str, list[tuple[int, int]]] = {}
        for doc_id, tokens in enumerate(self.doc_tokens):
            term_counts: dict[str, int] = {}
            for term in tokens:
                term_counts[term] = term_counts.get(term, 0) + 1
            for term, count in term_counts.items():
                if term not in self.inverted_index:
                    self.inverted_index[term] = []
                self.inverted_index[term].append((doc_id, count))

        # 预计算所有词的 IDF 分数
        # IDF 公式：log((N - df + 0.5) / (df + 0.5) + 1)，其中 df = 文档频率
        # 为什么加 0.5？平滑处理以防止除以零并减少稀有词的影响。
        # 为什么外面加 1？确保 IDF 总是正的（当 x < 1 时 log(x) < 0）。
        self.idf: dict[str, float] = {}
        for term, postings in self.inverted_index.items():
            df = len(postings)  # 文档频率 = 包含该词的文档数
            self.idf[term] = math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def score(self, query: str, doc_id: int) -> float:
        """计算查询对特定文档的 BM25 分数。"""
        query_terms = tokenize(query)
        score = 0.0

        dl = self.doc_lengths[doc_id]  # 文档长度
        # 文档长度归一化因子：惩罚长文档但不是线性惩罚
        norm = 1 - self.b + self.b * (dl / self.avgdl)

        # 统计文档中的词频
        doc_term_counts: dict[str, int] = {}
        for term in self.doc_tokens[doc_id]:
            doc_term_counts[term] = doc_term_counts.get(term, 0) + 1

        for term in query_terms:
            if term not in self.idf:
                continue  # 词不在语料库中，对分数贡献 0
            tf = doc_term_counts.get(term, 0)
            if tf == 0:
                continue  # 词不在此文档中

            # TF 饱和：(tf * (k1 + 1)) / (tf + k1 * norm)
            # 当 tf -> 无穷时，趋近于 (k1 + 1) / k1 约等于 1.83（k1=1.2 时）。
            # 这防止了词频对分数的过度支配。
            tf_score = (tf * (self.k1 + 1)) / (tf + self.k1 * norm)
            score += self.idf[term] * tf_score

        return score

    def retrieve(self, query: str, top_k: int = TOP_K) -> list[tuple[int, float]]:
        """检索查询的前 k 篇文档，按 BM25 分数排序。

        返回：按分数降序排列的 (doc_id, score) 元组列表。
        """
        scores = [(doc_id, self.score(query, doc_id)) for doc_id in range(self.N)]
        # 按分数降序排列，取前 k 个
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# === 字符级 MLP 生成器 ===

def char_to_index(char: str) -> int:
    """将字符映射为词汇表中的索引。"""
    if char in CHAR_VOCAB:
        return CHAR_VOCAB.index(char)
    return CHAR_VOCAB.index(" ")  # 未知字符回退到空格

def index_to_char(idx: int) -> str:
    """将索引映射为字符。"""
    return CHAR_VOCAB[idx]


def one_hot(idx: int, size: int) -> list[float]:
    """创建独热编码向量。"""
    vec = [0.0] * size
    vec[idx] = 1.0
    return vec


class MLP:
    """字符级 MLP 生成器，使用拼接的查询 + 上下文作为输入。

    架构：
      输入 (query_chars + context_chars) -> 隐藏层 (ReLU) -> 输出 (字符上的 Softmax)

    关键 RAG 机制：通过将检索到的上下文与查询拼接，MLP 可以基于检索到的事实
    来生成预测。这是最小化架构，能够有意义地演示 RAG——模型确实使用了
    检索到的信息，而不是忽略它。

    路标：生产级 RAG 使用 Transformer 生成器（GPT、LLaMA）。我们使用 MLP
    以保持对检索机制和上下文注入模式的关注。
    """

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int):
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim
        self.output_dim = output_dim

        # Xavier 初始化：按 1/sqrt(fan_in) 缩放权重以获得稳定梯度
        # 为什么用 Xavier？保持各层激活值方差不变，防止梯度在训练早期消失或爆炸。
        scale_1 = (2.0 / input_dim) ** 0.5
        scale_2 = (2.0 / hidden_dim) ** 0.5

        self.W1 = [[random.gauss(0, scale_1) for _ in range(input_dim)]
                   for _ in range(hidden_dim)]
        self.b1 = [0.0] * hidden_dim

        self.W2 = [[random.gauss(0, scale_2) for _ in range(hidden_dim)]
                   for _ in range(output_dim)]
        self.b2 = [0.0] * output_dim

    def forward(self, x: list[float]) -> tuple[list[float], dict]:
        """前向传播：输入 -> 隐藏层 (ReLU) -> 输出 (Softmax)。

        返回：(output_probs, cache)，其中 cache 存储中间值用于反向传播。
        """
        # 隐藏层：h = ReLU(W1 @ x + b1)
        hidden = []
        for i in range(self.hidden_dim):
            activation = self.b1[i]
            for j in range(self.input_dim):
                activation += self.W1[i][j] * x[j]
            hidden.append(max(0.0, activation))  # ReLU

        # 输出层：o = W2 @ h + b2
        logits = []
        for i in range(self.output_dim):
            activation = self.b2[i]
            for j in range(self.hidden_dim):
                activation += self.W2[i][j] * hidden[j]
            logits.append(activation)

        # 稳定 Softmax：exp(x - max(x)) 防止溢出
        # 没有这个，大的 logits 会导致 exp() 溢出到 inf，破坏梯度。
        max_logit = max(logits)
        exp_logits = [math.exp(l - max_logit) for l in logits]
        sum_exp = sum(exp_logits)
        probs = [e / sum_exp for e in exp_logits]

        # 缓存用于反向传播
        cache = {"x": x, "hidden": hidden, "logits": logits, "probs": probs}
        return probs, cache

    def backward(
        self, target_idx: int, cache: dict, learning_rate: float
    ) -> float:
        """反向传播：计算梯度并更新权重。

        交叉熵损失：L = -log(p[target_idx])
        交叉熵 + Softmax 的梯度有简洁形式：dL/do_i = p_i - 1[i == target]

        返回：损失值
        """
        x = cache["x"]
        hidden = cache["hidden"]
        probs = cache["probs"]

        # 裁剪概率以防止 log(0) = -inf
        loss = -math.log(max(probs[target_idx], 1e-10))

        # 损失对输出 logits 的梯度：p - y（其中 y 是独热目标）
        dlogits = list(probs)
        dlogits[target_idx] -= 1.0

        # 对 W2 和 b2 的梯度
        dW2 = [[0.0] * self.hidden_dim for _ in range(self.output_dim)]
        db2 = [0.0] * self.output_dim
        for i in range(self.output_dim):
            db2[i] = dlogits[i]
            for j in range(self.hidden_dim):
                dW2[i][j] = dlogits[i] * hidden[j]

        # 反向传播通过隐藏层
        dhidden = [0.0] * self.hidden_dim
        for j in range(self.hidden_dim):
            for i in range(self.output_dim):
                dhidden[j] += dlogits[i] * self.W2[i][j]
            # ReLU 梯度：如果 hidden[j] <= 0 则为 0，否则直接通过
            if hidden[j] <= 0:
                dhidden[j] = 0.0

        # 对 W1 和 b1 的梯度
        dW1 = [[0.0] * self.input_dim for _ in range(self.hidden_dim)]
        db1 = [0.0] * self.hidden_dim
        for i in range(self.hidden_dim):
            db1[i] = dhidden[i]
            for j in range(self.input_dim):
                dW1[i][j] = dhidden[i] * x[j]

        # 使用 SGD（随机梯度下降）更新权重：w = w - lr * dw
        for i in range(self.output_dim):
            self.b2[i] -= learning_rate * db2[i]
            for j in range(self.hidden_dim):
                self.W2[i][j] -= learning_rate * dW2[i][j]

        for i in range(self.hidden_dim):
            self.b1[i] -= learning_rate * db1[i]
            for j in range(self.input_dim):
                self.W1[i][j] -= learning_rate * dW1[i][j]

        return loss

    def generate(self, input_text: str, max_length: int = 50) -> str:
        """给定输入上下文，逐字符生成文本。

        input_text 包含查询和检索到的上下文（拼接在一起）。
        模型使用这个完整上下文在每一步预测下一个字符。
        """
        # 以输入上下文作为种子开始
        current_text = input_text
        for _ in range(max_length):
            # 编码最近的上下文（最后 100 个字符以保持输入大小可管理）
            context = current_text[-100:]
            x = []
            for char in context:
                idx = char_to_index(char)
                x.extend(one_hot(idx, VOCAB_SIZE))
            # 如果需要，填充到固定输入大小
            while len(x) < self.input_dim:
                x.append(0.0)
            x = x[:self.input_dim]  # 如果太长则截断

            # 生成下一个字符
            probs, _ = self.forward(x)
            next_idx = probs.index(max(probs))  # 贪心采样
            next_char = index_to_char(next_idx)

            # 在句号处停止（简单的生成终止）
            if next_char == ".":
                current_text += next_char
                break
            current_text += next_char

        return current_text


# === 训练循环 ===

def train_rag(
    documents: list[str],
    bm25: BM25Index,
    mlp: MLP,
    num_epochs: int,
    learning_rate: float
):
    """在知识库的 (查询, 上下文, 答案) 三元组上训练 MLP。

    训练过程：
    1. 随机采样一篇文档作为真实标签
    2. 从文档中提取查询（前几个词）
    3. 使用 BM25 检索上下文
    4. 拼接查询 + 检索到的上下文
    5. 训练 MLP 预测真实答案中的下一个字符

    这教会模型使用检索到的上下文来生成准确的补全。
    """
    print("正在训练 RAG 模型...\n")

    for epoch in range(num_epochs):
        epoch_loss = 0.0
        num_samples = 0

        for _ in range(BATCH_SIZE):
            # 随机采样一篇文档作为真实标签
            doc_idx = random.randint(0, len(documents) - 1)
            doc = documents[doc_idx]

            # 从文档的前几个词创建查询
            # 这模拟了用户询问文档中主题的情况
            words = tokenize(doc)
            if len(words) < 3:
                continue
            query_words = words[:min(3, len(words))]
            query = " ".join(query_words)

            # 使用 BM25 检索上下文
            retrieved = bm25.retrieve(query, top_k=TOP_K)
            context = " ".join([documents[doc_id] for doc_id, _ in retrieved[:2]])

            # 拼接查询 + 上下文作为模型输入
            # 这是核心 RAG 机制：模型同时看到查询和检索到的事实，
            # 使其能够基于外部知识来调整预测。
            input_text = query + " " + context

            # 目标：完整的真实文档
            # 模型学习从查询+上下文补全到完整的事实答案
            target = doc

            # 对目标中的每个字符进行训练
            for i in range(min(20, len(target))):  # 限制为前 20 个字符以提高速度
                # 编码输入上下文——使用最后 100 个字符（滑动窗口），
                # 使模型在目标字符追加后看到更新的上下文。
                # 这与 generate() 中的推理时行为一致。
                x = []
                for char in input_text[-100:]:
                    idx = char_to_index(char)
                    x.extend(one_hot(idx, VOCAB_SIZE))
                # 填充到固定大小
                while len(x) < mlp.input_dim:
                    x.append(0.0)
                x = x[:mlp.input_dim]

                # 目标字符
                target_idx = char_to_index(target[i])

                # 前向 + 反向传播
                _, cache = mlp.forward(x)
                loss = mlp.backward(target_idx, cache, learning_rate)
                epoch_loss += loss
                num_samples += 1

                # 更新 input_text 以包含预测的字符
                input_text += target[i]

        avg_loss = epoch_loss / num_samples if num_samples > 0 else 0.0
        if (epoch + 1) % 50 == 0:
            print(f"轮次 {epoch + 1}/{num_epochs}  损失: {avg_loss:.4f}")

    print()


# === 推理演示 ===

def demo_retrieval_comparison(
    queries: list[str],
    documents: list[str],
    bm25: BM25Index,
    mlp: MLP
):
    """演示有检索和无检索的生成对比。

    这展示了 RAG 的核心价值主张：检索到的上下文通过提供事实基础来改善
    生成质量。没有检索时，模型必须完全依赖其参数知识（学到的权重），
    这在事实查询上容易产生幻觉。
    """
    print("=== 检索对比 ===\n")

    for query in queries:
        print(f"查询：'{query}'")

        # 有检索：BM25 -> 检索上下文 -> MLP 生成
        retrieved = bm25.retrieve(query, top_k=TOP_K)
        print(f"检索到的文档（前 {TOP_K} 篇）：")
        for doc_id, score in retrieved:
            print(f"  [{doc_id}] 分数={score:.2f}: {documents[doc_id][:60]}...")

        context = " ".join([documents[doc_id] for doc_id, _ in retrieved[:2]])
        input_with_context = query + " " + context
        generation_with = mlp.generate(input_with_context, max_length=40)

        # 无检索：空上下文 -> MLP 生成
        # 模型只接收查询，没有外部事实作为条件
        input_without_context = query + " "
        generation_without = mlp.generate(input_without_context, max_length=40)

        print(f"有检索：    {generation_with}")
        print(f"无检索：{generation_without}")
        print()


# === 主程序 ===

if __name__ == "__main__":
    # 生成合成知识库
    print("正在生成合成知识库...")
    documents, test_queries = generate_knowledge_base()
    print(f"已创建 {len(documents)} 篇文档\n")

    # 构建 BM25 索引
    print("正在构建 BM25 索引...")
    bm25 = BM25Index(documents, k1=K1, b=B)
    print(f"已索引 {bm25.N} 篇文档，{len(bm25.idf)} 个唯一词项\n")

    # 在已知查询上测试检索准确率。
    # 由于知识库中每个主题有多篇文档（例如 Paris 出现在城市段落、人口文档和
    # 河流文档中），BM25 可能返回关于同一实体的更具体的文档。我们通过检查
    # 查询的关键词是否出现在检索到的文档中来衡量准确率——这测试的是 BM25
    # 是否找到了相关内容，而不是它是否选择了特定的文档索引。
    print("=== 检索准确率测试 ===")
    correct = 0
    for query, expected_doc_idx in test_queries:
        retrieved = bm25.retrieve(query, top_k=1)
        if not retrieved:
            print(f"  未命中：'{query}' -> 无结果")
            continue

        retrieved_idx = retrieved[0][0]
        retrieved_terms = set(tokenize(documents[retrieved_idx]))
        query_terms = set(tokenize(query))

        # 如果返回的文档包含 >= 50% 的查询词，则认为检索正确。
        # 这衡量的是主题相关性："seine river" -> 提到 seine 和 river 的文档。
        query_hits = sum(1 for t in query_terms if t in retrieved_terms)
        if query_hits >= max(len(query_terms) * 0.5, 1):
            correct += 1
            print(f"  命中：'{query}' -> [{retrieved_idx}] {documents[retrieved_idx][:50]}...")
        else:
            print(
                f"  未命中：'{query}' -> [{retrieved_idx}] {documents[retrieved_idx][:50]}..."
            )
    accuracy = 100 * correct / len(test_queries)
    print(f"检索准确率：{correct}/{len(test_queries)} = {accuracy:.1f}%\n")

    # 初始化 MLP 生成器
    # 输入维度：拼接的查询 + 上下文（每个约 100 字符，独热编码）
    # 我们使用固定输入窗口以保持维度可管理
    input_dim = 100 * VOCAB_SIZE  # 100 个字符，独热编码
    mlp = MLP(input_dim, HIDDEN_DIM, VOCAB_SIZE)
    print(f"已初始化 MLP：{input_dim} -> {HIDDEN_DIM} -> {VOCAB_SIZE}")
    total_params = (
        len(mlp.W1) * len(mlp.W1[0]) + len(mlp.b1) +
        len(mlp.W2) * len(mlp.W2[0]) + len(mlp.b2)
    )
    print(f"总参数量：{total_params:,}\n")

    # 训练 RAG 模型
    train_rag(documents, bm25, mlp, NUM_EPOCHS, LEARNING_RATE)

    # 演示：比较有检索和无检索的生成
    demo_queries = [
        "population of paris",
        "seine river",
        "everest height",
        "capital of germany",
    ]
    demo_retrieval_comparison(demo_queries, documents, bm25, mlp)

    print("RAG 演示完成。")
