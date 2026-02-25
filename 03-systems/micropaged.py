"""
vLLM 如何服务数千个并发请求——KV 缓存（KV-Cache）的分页内存分配，
以及可扩展 LLM 推理（Inference）背后的操作系统原理。
"""
# 参考文献：Kwon 等人，"Efficient Memory Management for Large Language Model Serving
# with PagedAttention"（2023）。https://arxiv.org/abs/2309.06180
# 另见：Yu 等人，"Orca: A Distributed Serving System for Transformer-Based Generative
# Models"（2022），持续批处理。

from __future__ import annotations

import math
import random
import time

random.seed(42)

# === 常量与超参数 ===

HEAD_DIM = 8       # 每个键/值向量的维度
N_HEADS = 2        # 注意力头的数量

# 页大小——核心调节参数。页越小 = 内部碎片越少但元数据开销越大。
# vLLM 默认使用 block_size=16；我们使用 4 以便观察行为。
PAGE_BLOCK_SIZE = 4     # 每个物理页存储的 KV 位置数
NUM_PHYSICAL_PAGES = 16 # 物理内存总预算（我们系统的"RAM"）

# 朴素分配器为每个请求预留此数量的位置，无论实际长度如何。
MAX_SEQ_LEN = 20

# 模拟参数
NUM_REQUESTS = 8
MAX_GEN_LEN = 12

# 提示：生产级 vLLM 在 80GB GPU 内存中管理数千个物理块，
# block_size=16、head_dim=128。我们的小参数保留了所有算法细节，
# 同时使模拟在终端中可读。


# === 辅助函数 ===
# 纯 Python 向量操作，用于注意力计算。无需矩阵——
# PagedAttention 对分散的 KV 页上的单个查询向量进行操作。

def rand_vec(dim: int) -> list[float]:
    """使用 1/sqrt(dim) 缩放的随机向量，保持点积量级为 O(1)。"""
    s = 1.0 / math.sqrt(dim)
    return [random.gauss(0.0, s) for _ in range(dim)]


def dot(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))


def vec_scale(v: list[float], s: float) -> list[float]:
    return [x * s for x in v]


def vec_add(a: list[float], b: list[float]) -> list[float]:
    return [x + y for x, y in zip(a, b)]


def softmax(scores: list[float]) -> list[float]:
    """稳定 Softmax：减去最大值防止 exp() 溢出。
    softmax(x_i) = exp(x_i - max(x)) / sum_j(exp(x_j - max(x)))"""
    if not scores:
        return []
    mx = max(scores)
    exps = [math.exp(x - mx) for x in scores]
    s = sum(exps)
    return [e / s for e in exps]


# === 物理内存池 ===
# 直觉：就像操作系统物理内存被分成固定大小的帧（通常 4KB），
# GPU 上用于 KV 缓存的内存被分成固定大小的块。通过页表的间接寻址
# 使高效的非连续分配成为可能。
PhysicalPage = list[tuple[list[float], list[float]]]  # 每个位置的 (key_vec, value_vec)


# === 朴素 KV 缓存分配器（基线）===
# 为每个请求预分配 max_seq_len 的连续存储（vLLM 之前的方法）。
# 浪费来源：内部碎片（短序列填不满）+ 预留碎片（为 max_seq_len 预留的
# 内存阻塞其他请求）。

class NaiveAllocator:
    """按最大可能长度为每个请求预分配连续 KV 存储。
    仅生成 5 个 Token 的请求仍占据 20 个槽位，阻塞其他请求。"""

    def __init__(self, max_seq_len: int, total_budget: int) -> None:
        self.max_seq_len = max_seq_len
        self.total_budget = total_budget
        self.allocated: dict[str, int] = {}  # rid -> 预留槽位
        self.used: dict[str, int] = {}       # rid -> 已使用槽位
        self.peak_allocated = 0

    def allocate(self, rid: str) -> bool:
        """预留 max_seq_len 个槽位。预算耗尽时返回 False。"""
        if sum(self.allocated.values()) + self.max_seq_len > self.total_budget:
            return False
        self.allocated[rid] = self.max_seq_len
        self.used[rid] = 0
        self.peak_allocated = max(self.peak_allocated, sum(self.allocated.values()))
        return True

    def append_token(self, rid: str) -> bool:
        if self.used.get(rid, 0) >= self.allocated.get(rid, 0):
            return False
        self.used[rid] += 1
        return True

    def free(self, rid: str) -> None:
        self.allocated.pop(rid, None)
        self.used.pop(rid, None)

    def utilization(self) -> float:
        a = sum(self.allocated.values())
        return sum(self.used.values()) / a if a > 0 else 0.0


# === 分页 KV 缓存分配器 ===
# 每个请求有一个块表，将逻辑页映射到物理页。
#
# 数学到代码的映射（与操作系统虚拟内存地址转换完全相同）：
#   KV 缓存端：              操作系统端：
#   logical_page = pos // BS    virtual_page = addr // PAGE_SIZE
#   offset = pos % BS           offset = addr % PAGE_SIZE
#   phys = block_table[page]    frame = page_table[virtual_page]
#   data = memory[phys][offset] byte = ram[frame * PAGE_SIZE + offset]

class PagedAllocator:
    """KV 缓存的按需页分配，模仿操作系统虚拟内存。

    关键洞察：生成 5 个 Token 的请求仅消耗 ceil(5/4) = 2 页，
    而非朴素分配会预留的 5 页（20 个槽位）。"""

    def __init__(self, num_pages: int, block_size: int) -> None:
        self.num_pages = num_pages
        self.block_size = block_size
        self.physical_memory: list[PhysicalPage] = [[] for _ in range(num_pages)]
        self.free_list: list[int] = list(range(num_pages))  # 类似操作系统空闲帧列表
        self.block_tables: dict[str, list[int]] = {}        # "页表"
        self.seq_lens: dict[str, int] = {}
        self.peak_pages_used = 0
        # 抢占：暂停请求的保存状态（类似交换空间）
        self.preempted: dict[str, tuple[int, list[PhysicalPage]]] = {}

    def _alloc_page(self) -> int | None:
        if not self.free_list:
            return None
        idx = self.free_list.pop()
        self.peak_pages_used = max(self.peak_pages_used, self.pages_used())
        return idx

    def _free_page(self, idx: int) -> None:
        self.physical_memory[idx] = []
        self.free_list.append(idx)

    def allocate_request(self, rid: str) -> bool:
        """空块表；页在首次 append_token 时惰性分配。"""
        if rid in self.block_tables:
            return False
        self.block_tables[rid] = []
        self.seq_lens[rid] = 0
        return True

    def append_token(self, rid: str, k: list[float], v: list[float]) -> bool:
        """追加 KV 数据。当前页已满时分配新页（"缺页"）。
        OOM 时返回 False——调用者必须抢占或拒绝。"""
        if rid not in self.block_tables:
            return False
        seq_len = self.seq_lens[rid]
        logical_page = seq_len // self.block_size
        if logical_page >= len(self.block_tables[rid]):
            phys = self._alloc_page()
            if phys is None:
                return False
            self.block_tables[rid].append(phys)
        # 生产级 vLLM 将头存储在独立池中以便合并访问
        self.physical_memory[self.block_tables[rid][logical_page]].append((k, v))
        self.seq_lens[rid] = seq_len + 1
        return True

    def free_request(self, rid: str) -> int:
        pages = self.block_tables.pop(rid, [])
        self.seq_lens.pop(rid, None)
        for p in pages:
            self._free_page(p)
        return len(pages)

    def preempt(self, rid: str) -> bool:
        """保存 KV 数据并释放页——类似操作系统将进程交换到磁盘。
        vLLM 使用基于重计算的抢占（更便宜）；我们为清晰起见使用复制。"""
        if rid not in self.block_tables:
            return False
        pages = self.block_tables.pop(rid)
        saved = [list(self.physical_memory[p]) for p in pages]
        for p in pages:
            self._free_page(p)
        self.preempted[rid] = (self.seq_lens.pop(rid, 0), saved)
        return True

    def resume(self, rid: str) -> bool:
        """分配新页并恢复保存的 KV 数据。"""
        if rid not in self.preempted:
            return False
        seq_len, saved = self.preempted.pop(rid)
        new_pages: list[int] = []
        for page_data in saved:
            phys = self._alloc_page()
            if phys is None:  # 仍然 OOM——重新搁置
                for p in new_pages:
                    self._free_page(p)
                self.preempted[rid] = (seq_len, saved)
                return False
            self.physical_memory[phys] = list(page_data)
            new_pages.append(phys)
        self.block_tables[rid] = new_pages
        self.seq_lens[rid] = seq_len
        return True

    def pages_used(self) -> int:
        return self.num_pages - len(self.free_list)

    def slots_allocated(self) -> int:
        return self.pages_used() * self.block_size

    def utilization(self) -> float:
        a = self.slots_allocated()
        return sum(self.seq_lens.values()) / a if a > 0 else 0.0


# === 束搜索（Beam Search）的写时复制 ===
# 多个 beam 共享相同的前缀页。只有当 beam 发散（写入不同 Token）时才复制页。
#
# 直觉：Unix 中的 fork() 对进程内存使用 COW。两个子进程共享父进程的页，
# 直到其中一个写入，触发仅复制该页。

class CopyOnWriteManager:
    """带引用计数的页共享，用于束搜索（Beam Search）。"""

    def __init__(self, allocator: PagedAllocator) -> None:
        self.allocator = allocator
        self.ref_counts: dict[int, int] = {}  # 物理页 -> 引用计数

    def fork(self, src: str, dst: str) -> bool:
        """复制块表（类似 Unix fork）。共享页的 ref_count++。"""
        if src not in self.allocator.block_tables:
            return False
        pages = self.allocator.block_tables[src]
        self.allocator.block_tables[dst] = list(pages)
        self.allocator.seq_lens[dst] = self.allocator.seq_lens[src]
        for p in pages:
            self.ref_counts[p] = self.ref_counts.get(p, 1) + 1
        return True

    def cow(self, rid: str, logical_page: int) -> int | None:
        """写入前复制共享页。若为唯一所有者（ref_count==1）则无操作。
        返回要写入的物理页索引。"""
        bt = self.allocator.block_tables.get(rid)
        if bt is None or logical_page >= len(bt):
            return None
        old = bt[logical_page]
        rc = self.ref_counts.get(old, 1)
        if rc <= 1:
            return old  # 唯一所有者，原地写入
        # 共享——必须复制（COW 触发）
        new = self.allocator._alloc_page()
        if new is None:
            return None
        self.allocator.physical_memory[new] = list(self.allocator.physical_memory[old])
        bt[logical_page] = new
        self.ref_counts[old] = rc - 1
        self.ref_counts[new] = 1
        return new


# === 分页注意力计算 ===
# attention(q, K, V) = softmax(qK^T / sqrt(d)) V
# 数学与标准注意力完全相同；唯一区别是 K,V 的行存储在
# 非连续的物理页中，通过块表间接寻址来访问。

def paged_attention(
    query: list[float], block_table: list[int],
    phys_mem: list[PhysicalPage], seq_len: int, block_size: int,
) -> list[float]:
    """对分页 KV 缓存的注意力计算。实际 vLLM 在单个 CUDA 内核中
    融合了 gather+attention 以提高内存带宽效率。"""
    d = len(query)
    scale = 1.0 / math.sqrt(d)

    # 从分散的页中收集 K,V——PagedAttention 的核心操作
    keys: list[list[float]] = []
    vals: list[list[float]] = []
    for pos in range(seq_len):
        phys_page = block_table[pos // block_size]
        k, v = phys_mem[phys_page][pos % block_size]
        keys.append(k)
        vals.append(v)

    # 标准缩放点积：scores_i = q . k_i / sqrt(d)
    scores = [dot(query, k) * scale for k in keys]
    weights = softmax(scores)
    out = [0.0] * d
    for w, v in zip(weights, vals):
        out = vec_add(out, vec_scale(v, w))
    return out


def contiguous_attention(
    query: list[float], keys: list[list[float]], vals: list[list[float]],
) -> list[float]:
    """使用连续 KV 数组的标准注意力。正确性参考。"""
    d = len(query)
    scale = 1.0 / math.sqrt(d)
    weights = softmax([dot(query, k) * scale for k in keys])
    out = [0.0] * d
    for w, v in zip(weights, vals):
        out = vec_add(out, vec_scale(v, w))
    return out


# === 正确性验证 ===
# 证明分页注意力 = 连续注意力，精确到浮点精度。
# 块表是透明的间接寻址——数学不知道 K,V 是分散存储的。

def verify_correctness() -> None:
    print("=" * 60)
    print("正确性验证")
    print("分页注意力必须与连续注意力完全匹配。")
    print("=" * 60)

    alloc = PagedAllocator(NUM_PHYSICAL_PAGES, PAGE_BLOCK_SIZE)
    alloc.allocate_request("v")
    all_k: list[list[float]] = []
    all_v: list[list[float]] = []
    seq_len = 13  # 非 PAGE_BLOCK_SIZE 的倍数，测试余数处理

    for _ in range(seq_len):
        k, v = rand_vec(HEAD_DIM), rand_vec(HEAD_DIM)
        all_k.append(k)
        all_v.append(v)
        alloc.append_token("v", k, v)

    q = rand_vec(HEAD_DIM)
    paged_out = paged_attention(q, alloc.block_tables["v"], alloc.physical_memory,
                                seq_len, PAGE_BLOCK_SIZE)
    contig_out = contiguous_attention(q, all_k, all_v)
    diff = max(abs(a - b) for a, b in zip(paged_out, contig_out))

    print(f"\n  序列长度：{seq_len}（{math.ceil(seq_len / PAGE_BLOCK_SIZE)} 页）")
    print(f"  最大绝对差：{diff:.2e}")
    print(f"  结果：{'通过' if diff < 1e-10 else '失败'}")
    alloc.free_request("v")
    print()


# === 推理服务模拟 ===
# 多个不同长度的并发请求。朴素分配器为每个请求预留 MAX_SEQ_LEN；
# 分页分配器则增量增长。这就是 vLLM 2-4 倍吞吐量优势变得可见的地方。

def simulate_serving() -> None:
    print("=" * 60)
    print("推理服务模拟")
    print(f"  {NUM_PHYSICAL_PAGES} 页 x {PAGE_BLOCK_SIZE} 槽位 = "
          f"{NUM_PHYSICAL_PAGES * PAGE_BLOCK_SIZE} 总计 | "
          f"朴素方式每请求预留 {MAX_SEQ_LEN}")
    print("=" * 60)

    reqs: list[tuple[str, int, int, int]] = []  # (id, 到达, 提示, 生成)
    for i in range(NUM_REQUESTS):
        reqs.append((chr(65 + i), i * 2, random.randint(2, 6), random.randint(3, MAX_GEN_LEN)))
    total_steps = max(a + p + g for _, a, p, g in reqs) + 1

    naive = NaiveAllocator(MAX_SEQ_LEN, NUM_PHYSICAL_PAGES * PAGE_BLOCK_SIZE)
    n_active: dict[str, int] = {}
    n_done: list[str] = []
    n_rejected: list[str] = []
    n_util: list[float] = []

    paged = PagedAllocator(NUM_PHYSICAL_PAGES, PAGE_BLOCK_SIZE)
    p_active: dict[str, int] = {}
    p_done: list[str] = []
    p_rejected: list[str] = []
    p_util: list[float] = []
    p_preempted: list[str] = []

    print("\n--- 时间线 ---\n")
    for step in range(total_steps):
        ev: list[str] = []
        # 到达
        for rid, arrive, prompt, gen in reqs:
            if arrive != step:
                continue
            total = prompt + gen
            if naive.allocate(rid):
                n_active[rid] = total
            else:
                n_rejected.append(rid)
                ev.append(f"[朴素] {rid} 被拒绝")
            if paged.allocate_request(rid):
                p_active[rid] = total
            else:
                p_rejected.append(rid)

        # 如果有空间则恢复被抢占的请求
        for pid in list(p_preempted):
            if paged.resume(pid):
                p_preempted.remove(pid)
                for rid, _, prompt, gen in reqs:
                    if rid == pid:
                        p_active[pid] = max(0, prompt + gen - paged.seq_lens.get(pid, 0))
                ev.append(f"[分页] {pid} 已恢复")

        # 处理 Token——每个活跃请求每步一个
        for rid in list(n_active):
            naive.append_token(rid)
            n_active[rid] -= 1
            if n_active[rid] <= 0:
                naive.free(rid)
                del n_active[rid]
                n_done.append(rid)
                ev.append(f"[朴素] {rid} 完成")

        for rid in list(p_active):
            k, v = rand_vec(HEAD_DIM), rand_vec(HEAD_DIM)
            ok = paged.append_token(rid, k, v)
            if not ok:
                victims = [r for r in p_active if r != rid]
                if victims:
                    victim = victims[-1]
                    paged.preempt(victim)
                    p_preempted.append(victim)
                    del p_active[victim]
                    ev.append(f"[分页] 抢占 {victim}")
                    ok = paged.append_token(rid, k, v)
            if ok:
                p_active[rid] -= 1
            if p_active.get(rid, 1) <= 0:
                freed = paged.free_request(rid)
                del p_active[rid]
                p_done.append(rid)
                ev.append(f"[分页] {rid} 完成（释放 {freed} 页）")

        n_util.append(naive.utilization())
        p_util.append(paged.utilization())
        if ev:
            for e in ev:
                print(f"  步骤 {step:2d}：{e}")

    # 结果
    avg_n = sum(n_util) / len(n_util) if n_util else 0
    avg_p = sum(p_util) / len(p_util) if p_util else 0

    print("\n" + "=" * 60)
    print("内存利用率对比")
    print("=" * 60)
    print(f"\n  朴素：peak={naive.peak_allocated} 槽位 | "
          f"平均利用率={avg_n * 100:.1f}% | 完成={len(n_done)} 拒绝={len(n_rejected)}")
    print(f"  分页：peak={paged.peak_pages_used}/{NUM_PHYSICAL_PAGES} 页 | "
          f"平均利用率={avg_p * 100:.1f}% | 完成={len(p_done)} 拒绝={len(p_rejected)}")
    if avg_n > 0:
        print(f"\n  利用率提升：{(avg_p - avg_n) / avg_n * 100:+.1f}%")
    print(f"  朴素方式拒绝了 {len(n_rejected)} 个请求；分页方式服务了全部 {len(p_done)} 个。")


# === 束搜索的写时复制演示 ===
# beam 共享前缀页，仅在发散时复制。无 COW 时，beam_width=4、
# 8 个 Token 前缀需要 4*2=8 页。有 COW：2 个共享 + 仅在发散时复制。

def demo_cow() -> None:
    print("\n" + "=" * 60)
    print("束搜索（Beam Search）的写时复制")
    print("=" * 60)

    alloc = PagedAllocator(NUM_PHYSICAL_PAGES, PAGE_BLOCK_SIZE)
    cow = CopyOnWriteManager(alloc)
    beam_width = 4

    # 构建共享前缀
    alloc.allocate_request("b0")
    prefix_len = 8
    for _ in range(prefix_len):
        alloc.append_token("b0", rand_vec(HEAD_DIM), rand_vec(HEAD_DIM))

    prefix_pages = len(alloc.block_tables["b0"])
    print(f"\n  前缀：{prefix_len} 个位置，{prefix_pages} 页")

    # 复制 beam——零拷贝，仅共享页引用
    for i in range(1, beam_width):
        cow.fork("b0", f"b{i}")
    print(f"  {beam_width} 次 fork 后：{alloc.pages_used()} 页（共享，无复制）")
    print(f"  无 COW 将需要：{prefix_pages * beam_width} 页")

    # 每个 beam 发散——COW 在共享的最后一页上触发
    for i in range(beam_width):
        cow.cow(f"b{i}", len(alloc.block_tables[f"b{i}"]) - 1)
        alloc.append_token(f"b{i}", rand_vec(HEAD_DIM), rand_vec(HEAD_DIM))

    pages_with_cow = alloc.pages_used()
    # 无 COW：每个 beam 需要完整前缀副本 + 发散 Token 的新页
    pages_without = prefix_pages * beam_width + beam_width
    saved = pages_without - pages_with_cow

    print(f"  发散后：{pages_with_cow} 页（COW）vs {pages_without}（朴素）")
    print(f"  节省的页数：{saved}（{saved / pages_without * 100:.0f}%）")

    for i in range(beam_width):
        alloc.free_request(f"b{i}")

    print(f"\n  共享前缀越长 = 节省越多。prefix=1024、beam=4 时，")
    print(f"  COW 避免复制约 3072 个 KV 位置的页。")


# === 持续批处理演示 ===
# 分页使细粒度的内存释放成为可能，与 Orca 风格的持续批处理协同：
# 页释放后新请求立即启动，无需等待整个批次完成。

def demo_continuous_batching() -> None:
    print("\n" + "=" * 60)
    print("持续批处理")
    print("=" * 60)

    alloc = PagedAllocator(NUM_PHYSICAL_PAGES, PAGE_BLOCK_SIZE)
    b1 = [("S1", 5), ("S2", 3), ("S3", 7)]
    b2 = [("S4", 4), ("S5", 6)]
    max_b1 = max(t for _, t in b1)
    static = max_b1 + max(t for _, t in b2)
    print(f"\n  静态批处理：批次 2 等待 {max_b1} 步 -> 总计 {static}")

    active: dict[str, int] = {}
    done_at: dict[str, int] = {}
    for rid, toks in b1 + b2:
        alloc.allocate_request(rid)
        active[rid] = toks

    for step in range(30):
        if not active:
            break
        for rid in list(active):
            alloc.append_token(rid, rand_vec(HEAD_DIM), rand_vec(HEAD_DIM))
            active[rid] -= 1
            if active[rid] <= 0:
                freed = alloc.free_request(rid)
                del active[rid]
                done_at[rid] = step
                print(f"    步骤 {step}：{rid} 完成（释放 {freed} 页）")

    cont = max(done_at.values())
    print(f"\n  静态：{static} | 持续：{cont} | "
          f"节省：{(static - cont) / static * 100:.0f}%")


# === 内部碎片分析 ===
# 分页的代价：最后一页可能未完全填满。但每个请求的最大浪费
# 是 PAGE_BLOCK_SIZE-1 个槽位（3），而朴素方式是 MAX_SEQ_LEN-1（19）。

def analyze_fragmentation() -> None:
    print("\n" + "=" * 60)
    print("内部碎片分析")
    print("=" * 60)
    print(f"\n  {'Seq':>4} {'Pg':>3} {'PgW':>4} {'PgF%':>6} {'NvW':>4} {'NvF%':>6}")
    print("  " + "-" * 30)
    for sl in [1, 4, 5, 8, 9, 13, 20]:
        pg = math.ceil(sl / PAGE_BLOCK_SIZE)
        pw = pg * PAGE_BLOCK_SIZE - sl
        nw = MAX_SEQ_LEN - sl
        print(f"  {sl:>4} {pg:>3} {pw:>4} {pw / (pg * PAGE_BLOCK_SIZE) * 100:>5.1f}% "
              f"{nw:>4} {nw / MAX_SEQ_LEN * 100:>5.1f}%")
    print(f"\n  最坏情况：分页={PAGE_BLOCK_SIZE - 1} 槽位 | "
          f"朴素={MAX_SEQ_LEN - 1} 槽位 | "
          f"朴素浪费是分页的 {(MAX_SEQ_LEN - 1) // (PAGE_BLOCK_SIZE - 1)} 倍")


# === 主程序 ===

def main() -> None:
    print("=" * 60)
    print("  PagedAttention（分页注意力）")
    print("  将操作系统虚拟内存原理应用于 KV 缓存管理")
    print("=" * 60)
    print(f"\n  HEAD_DIM={HEAD_DIM}  N_HEADS={N_HEADS}  "
          f"PAGE_BLOCK_SIZE={PAGE_BLOCK_SIZE}  PAGES={NUM_PHYSICAL_PAGES}")
    print(f"  总容量：{NUM_PHYSICAL_PAGES * PAGE_BLOCK_SIZE} 个槽位\n")

    t0 = time.time()
    verify_correctness()
    simulate_serving()
    demo_cow()
    demo_continuous_batching()
    analyze_fragmentation()
    print(f"\n总运行时间：{time.time() - t0:.2f}s")


if __name__ == "__main__":
    main()
