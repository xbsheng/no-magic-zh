"""
两个网络的对抗——生成器（Generator）如何学会欺骗判别器（Discriminator），以及为什么这种均衡如此脆弱。
"""
# 参考文献：Goodfellow et al., "Generative Adversarial Nets" (2014).
# https://arxiv.org/abs/1406.2661
# 这个 2D 实现保留了论文中完全一致的极小极大博弈，只是将深度卷积网络处理图像的规模
# 缩小到了在点云上使用约 500 个参数（Parameter）的 MLP。
# 完成"生成模型三部曲"：扩散（Diffusion）去噪、VAE（变分自编码器）从潜空间（Latent Space）解码、GAN（生成对抗网络）欺骗判别器。

from __future__ import annotations

import math
import random

random.seed(42)


# === 常量与超参数 ===

# 数据
NUM_POINTS = 800  # 训练数据大小（2D 螺旋线，与 microdiffusion.py 一致）

# 生成器架构：noise_dim -> hidden -> 2D 输出
NOISE_DIM = 8      # 输入噪声向量维度（潜空间）
GEN_HIDDEN = 16    # 生成器隐藏层宽度

# 判别器架构：2D 输入 -> hidden -> 1（真/假概率）
DISC_HIDDEN = 16   # 判别器隐藏层宽度

# 训练
NUM_STEPS = 1500     # 总训练步数
BATCH_SIZE = 16      # 每个训练步的数据点数——比典型值（32-64）更小，以保证
# 标量自动求导运行时间在 7 分钟内。生产级 GAN 使用数百个。
LEARNING_RATE = 0.005
BETA1 = 0.5          # Adam 动量（Momentum）衰减系数——比典型的 0.9 更低，因为 GAN 受益于
# 更少的动量。高动量会导致优化器（Optimizer）越过对手设定的移动目标，从而使训练不稳定。
BETA2 = 0.999
EPS_ADAM = 1e-8

# 路标：总共约 500 个参数。生产级 GAN（StyleGAN、BigGAN）有数百万个参数。
# 架构是相同的对抗博弈；只有网络容量不同。


# === 合成数据生成 ===

def generate_spiral(num_points: int) -> list[tuple[float, float]]:
    """生成用于训练的 2D 螺旋线点云。

    与 microdiffusion.py 使用相同的螺旋线，便于直接比较生成模型。
    螺旋线的半径随角度线性增长，创建一个非平凡分布，用于测试生成器（Generator）
    是否学到了结构，而不仅仅是高斯分布。
    """
    points = []
    for i in range(num_points):
        theta = (i / num_points) * 4 * math.pi  # 2 圈完整旋转
        r = theta / (2 * math.pi)

        x = r * math.cos(theta) + random.gauss(0, 0.05)
        y = r * math.sin(theta) + random.gauss(0, 0.05)

        points.append((x, y))

    return points


# === 标量自动求导引擎 ===

class Value:
    """带有反向模式自动微分的标量值。

    与 microgpt.py 的 Value 类接口相同，扩展了 sigmoid() 用于判别器（Discriminator）
    的输出激活函数（Activation Function）。

    通过 ._children 和 ._local_grads 跟踪计算历史，利用链式法则进行梯度（Gradient）
    计算。每次前向操作存储其局部导数 (dout/dinput) 作为闭包，然后 backward() 按反向
    拓扑序遍历计算图，累积梯度。
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data: float, children: tuple = (), local_grads: tuple = ()):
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

    def __neg__(self):
        return self * -1

    def __radd__(self, other):
        return self + other

    def __sub__(self, other):
        return self + (-other)

    def __rsub__(self, other):
        return other + (-self)

    def __rmul__(self, other):
        return self * other

    def __truediv__(self, other):
        return self * (other ** -1)

    def __rtruediv__(self, other):
        return other * (self ** -1)

    def relu(self):
        # d(relu(x))/dx = 1 if x > 0 else 0
        return Value(max(0, self.data), (self,), (float(self.data > 0),))

    def tanh(self):
        # d(tanh(x))/dx = 1 - tanh(x)^2
        t = math.tanh(self.data)
        return Value(t, (self,), (1 - t ** 2,))

    def sigmoid(self):
        """逻辑 Sigmoid 函数：sigma(x) = 1 / (1 + exp(-x))。

        判别器（Discriminator）的输出激活函数——将任意实数压缩到 (0, 1) 区间，
        解释为 P(输入是真实的)。导数有简洁的闭式形式：
            d(sigma(x))/dx = sigma(x) * (1 - sigma(x))

        数值稳定性：将输入裁剪到 [-500, 500] 以防止 exp() 溢出。
        """
        # 裁剪以防止大负值时 exp() 溢出
        clamped = max(-500, min(500, self.data))
        s = 1.0 / (1.0 + math.exp(-clamped))
        return Value(s, (self,), (s * (1 - s),))

    def log(self):
        # d(log(x))/dx = 1/x
        # 调用者必须确保 self.data > 0（使用下面的 safe_log）
        return Value(math.log(self.data), (self,), (1 / self.data,))

    def backward(self):
        """通过反向模式自动微分计算梯度（Gradient）。"""
        topo = []
        visited = set()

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


def safe_log(prob: Value) -> Value:
    """裁剪对数以保证数值稳定性。

    防止 log(0) = -inf 破坏梯度计算。将值裁剪到 1e-10 得到
    log(1e-10) ≈ -23，这是有限的且保持梯度流动。
    保留子节点以便梯度可以通过计算图传播。
    """
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


# === 网络定义 ===

def make_weights(nrows: int, ncols: int) -> list[list[Value]]:
    """Xavier/Glorot 初始化：std = sqrt(2 / (fan_in + fan_out))。

    保持各层的激活值方差稳定，防止梯度消失/爆炸问题，
    这个问题会在 GAN 训练开始前就扼杀训练。
    """
    std = math.sqrt(2.0 / (nrows + ncols))
    return [[Value(random.gauss(0, std)) for _ in range(ncols)] for _ in range(nrows)]


def make_bias(n: int) -> list[Value]:
    """零初始化偏置（Bias）向量。"""
    return [Value(0.0) for _ in range(n)]


def linear(x: list[Value], w: list[list[Value]], b: list[Value]) -> list[Value]:
    """y = W @ x + b。基本的神经网络运算。"""
    return [
        sum(w_row[j] * x[j] for j in range(len(x))) + b[i]
        for i, w_row in enumerate(w)
    ]


class Generator:
    """将随机噪声映射为 2D 点。

    架构：noise_dim -> hidden (ReLU) -> hidden (ReLU) -> 2D 输出 (tanh)

    Tanh 输出将生成的点限制在每个坐标的 [-1, 1] 范围内，与螺旋线数据的大致范围匹配。
    如果不加限制，生成器在训练早期可能产生任意大的值，使判别器的任务变得极其简单，
    从而阻止有用的梯度信号回传。
    """

    def __init__(self):
        # 第 1 层：噪声 -> 隐藏层
        self.w1 = make_weights(GEN_HIDDEN, NOISE_DIM)
        self.b1 = make_bias(GEN_HIDDEN)

        # 第 2 层：隐藏层 -> 隐藏层
        self.w2 = make_weights(GEN_HIDDEN, GEN_HIDDEN)
        self.b2 = make_bias(GEN_HIDDEN)

        # 第 3 层：隐藏层 -> 2D 输出
        self.w3 = make_weights(2, GEN_HIDDEN)
        self.b3 = make_bias(2)

    def forward(self, z: list[Value]) -> list[Value]:
        """前向传播：噪声向量 z -> 2D 点。"""
        h = linear(z, self.w1, self.b1)
        h = [v.relu() for v in h]

        h = linear(h, self.w2, self.b2)
        h = [v.relu() for v in h]

        out = linear(h, self.w3, self.b3)
        # tanh 将输出限制在 [-1, 1]，大致匹配螺旋线数据范围
        return [v.tanh() for v in out]

    def parameters(self) -> list[Value]:
        """将所有生成器权重（Weight）展平为单个列表，供优化器使用。"""
        params = []
        for matrix in [self.w1, self.w2, self.w3]:
            for row in matrix:
                params.extend(row)
        for bias in [self.b1, self.b2, self.b3]:
            params.extend(bias)
        return params


class Discriminator:
    """将 2D 点分类为真实或生成的。

    架构：2D 输入 -> hidden (ReLU) -> hidden (ReLU) -> 1 (sigmoid)

    Sigmoid 输出解释为 P(输入是真实的)。判别器（Discriminator）被训练为对真实数据输出 1，
    对生成数据输出 0——而生成器（Generator）被训练为让判别器对生成数据输出 1。
    """

    def __init__(self):
        # 第 1 层：2D -> 隐藏层
        self.w1 = make_weights(DISC_HIDDEN, 2)
        self.b1 = make_bias(DISC_HIDDEN)

        # 第 2 层：隐藏层 -> 隐藏层
        self.w2 = make_weights(DISC_HIDDEN, DISC_HIDDEN)
        self.b2 = make_bias(DISC_HIDDEN)

        # 第 3 层：隐藏层 -> 1（标量输出）
        self.w3 = make_weights(1, DISC_HIDDEN)
        self.b3 = make_bias(1)

    def forward(self, x: list[Value]) -> Value:
        """前向传播：2D 点 -> P(真实)。"""
        h = linear(x, self.w1, self.b1)
        h = [v.relu() for v in h]

        h = linear(h, self.w2, self.b2)
        h = [v.relu() for v in h]

        out = linear(h, self.w3, self.b3)
        # Sigmoid 将输出压缩到 (0, 1)——解释为真实的概率
        return out[0].sigmoid()

    def parameters(self) -> list[Value]:
        """将所有判别器权重展平为单个列表，供优化器使用。"""
        params = []
        for matrix in [self.w1, self.w2, self.w3]:
            for row in matrix:
                params.extend(row)
        for bias in [self.b1, self.b2, self.b3]:
            params.extend(bias)
        return params


# === 损失函数 ===

def discriminator_loss(
    d_real_scores: list[Value],
    d_fake_scores: list[Value],
) -> Value:
    """判别器极小极大目标：最大化 log(D(x)) + log(1 - D(G(z)))。

    等价地，最小化其负值：
        L_D = -[mean(log(D(x_real))) + mean(log(1 - D(G(z))))]

    判别器希望 D(real) = 1（log(1) = 0，损失最小）且
    D(fake) = 0（log(1-0) = 0，损失最小）。这是标准的二元交叉熵，
    标签为 1 表示真实，0 表示伪造。
    """
    # log(D(x_real))——希望 D(real) 接近 1
    real_loss = sum(safe_log(score) for score in d_real_scores) / len(d_real_scores)

    # log(1 - D(G(z)))——希望 D(fake) 接近 0
    fake_loss = sum(safe_log(1 - score) for score in d_fake_scores) / len(d_fake_scores)

    # 取负是因为我们最小化损失，但目标是最大化
    return -(real_loss + fake_loss)


def generator_loss_nonsaturating(d_fake_scores: list[Value]) -> Value:
    """非饱和生成器损失（Loss）：最大化 log(D(G(z)))。

    原始极小极大公式让生成器最小化 log(1 - D(G(z)))，
    但这在训练早期会饱和：当 D 自信地拒绝伪造样本时
    （D(G(z)) ≈ 0），log(1 - 0) ≈ 0，梯度几乎消失。

    非饱和变体翻转了目标：最大化 log(D(G(z)))。
    当 D(G(z)) ≈ 0 时，log(0) ≈ -inf 提供强梯度信号，
    推动 G 改进。相同的不动点（纳什均衡在 D = 0.5），
    但训练早期的梯度动态好得多。

    Goodfellow et al. (2014)，第 3 节："这种替代公式在学习早期
    提供了更强的梯度。"
    """
    # -log(D(G(z)))——希望 D(fake) 接近 1
    return -(sum(safe_log(score) for score in d_fake_scores) / len(d_fake_scores))


# === Adam 优化器 ===

class Adam:
    """Adam 优化器（Optimizer），具有逐参数自适应学习率（Learning Rate）。

    为每个参数维护一阶矩（动量）和二阶矩（方差）估计，
    并在早期步骤进行偏置校正。
    """

    def __init__(self, params: list[Value], lr: float = 0.001,
                 beta1: float = 0.5, beta2: float = 0.999):
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.m = [0.0] * len(params)  # 一阶矩
        self.v = [0.0] * len(params)  # 二阶矩
        self.t = 0  # 步数计数器

    def step(self):
        """对所有参数执行一步 Adam 更新。"""
        self.t += 1
        for i, param in enumerate(self.params):
            self.m[i] = self.beta1 * self.m[i] + (1 - self.beta1) * param.grad
            self.v[i] = self.beta2 * self.v[i] + (1 - self.beta2) * param.grad ** 2

            m_hat = self.m[i] / (1 - self.beta1 ** self.t)
            v_hat = self.v[i] / (1 - self.beta2 ** self.t)

            param.data -= self.lr * m_hat / (math.sqrt(v_hat) + EPS_ADAM)

    def zero_grad(self):
        """在下一次反向传播前将所有参数梯度重置为零。"""
        for param in self.params:
            param.grad = 0.0


# === 模式崩溃检测 ===

def detect_mode_collapse(
    generated_points: list[tuple[float, float]],
    threshold_std: float = 0.05,
) -> tuple[bool, float, float]:
    """检查生成器是否已崩溃为产生几乎相同的输出。

    模式崩溃是最常见的 GAN 失败模式：生成器发现一个能可靠欺骗判别器的点
    （或小区域）后就停止探索。所有生成的样本聚集在该点，忽略数据分布的其余部分。

    检测方法：如果生成点的标准差在任一坐标上低于 threshold_std，
    则生成器可能已经崩溃。

    返回 (collapsed, std_x, std_y)。
    """
    n = len(generated_points)
    if n < 2:
        return False, 0.0, 0.0

    mean_x = sum(p[0] for p in generated_points) / n
    mean_y = sum(p[1] for p in generated_points) / n

    var_x = sum((p[0] - mean_x) ** 2 for p in generated_points) / n
    var_y = sum((p[1] - mean_y) ** 2 for p in generated_points) / n

    std_x = math.sqrt(var_x)
    std_y = math.sqrt(var_y)

    collapsed = std_x < threshold_std or std_y < threshold_std
    return collapsed, std_x, std_y


# === 训练循环 ===

def sample_noise(batch_size: int, noise_dim: int) -> list[list[Value]]:
    """从标准高斯分布采样一批噪声向量。

    生成器的输入：随机向量 z ~ N(0, I)。生成器学习将这个简单分布映射到复杂的
    数据分布。噪声维度控制潜空间（Latent Space）容量——太小则生成器无法表示
    完整的数据分布，太大则训练更困难。
    """
    return [
        [Value(random.gauss(0, 1)) for _ in range(noise_dim)]
        for _ in range(batch_size)
    ]


def scale_point(point: tuple[float, float]) -> list[Value]:
    """将原始数据点转换为 Value 节点，缩放到大约 [-1, 1]。

    螺旋线半径最大约 2，所以除以 2 可以使大多数点保持在 [-1, 1] 范围内，
    与生成器的 tanh 输出范围匹配。
    """
    return [Value(point[0] / 2.0), Value(point[1] / 2.0)]


if __name__ == "__main__":
    print("=" * 70)
    print("2D 螺旋线上的生成对抗网络")
    print("=" * 70)
    print()

    # -- 生成训练数据 --
    print("正在生成训练数据...")
    data = generate_spiral(NUM_POINTS)

    # 计算真实数据统计量（在缩放后的数据上，与生成器输出范围匹配）
    scaled_data = [(p[0] / 2.0, p[1] / 2.0) for p in data]
    n = len(scaled_data)
    real_mean_x = sum(p[0] for p in scaled_data) / n
    real_mean_y = sum(p[1] for p in scaled_data) / n
    real_std_x = math.sqrt(sum((p[0] - real_mean_x) ** 2 for p in scaled_data) / n)
    real_std_y = math.sqrt(sum((p[1] - real_mean_y) ** 2 for p in scaled_data) / n)

    print(f"  训练集：{NUM_POINTS} 个点（2D 螺旋线）")
    print(f"  缩放后均值：({real_mean_x:.4f}, {real_mean_y:.4f})")
    print(f"  缩放后标准差：({real_std_x:.4f}, {real_std_y:.4f})")
    print()

    # -- 初始化网络 --
    gen = Generator()
    disc = Discriminator()

    gen_params = gen.parameters()
    disc_params = disc.parameters()

    print(f"生成器：     {len(gen_params)} 个参数")
    print(f"  架构：{NOISE_DIM} -> {GEN_HIDDEN} (ReLU) -> {GEN_HIDDEN} (ReLU) -> 2 (tanh)")
    print(f"判别器：{len(disc_params)} 个参数")
    print(f"  架构：2 -> {DISC_HIDDEN} (ReLU) -> {DISC_HIDDEN} (ReLU) -> 1 (sigmoid)")
    print()

    # 分开的优化器——两个网络是对手，不是合作者。
    # 每个优化器只能看到自己网络的参数。
    opt_gen = Adam(gen_params, lr=LEARNING_RATE, beta1=BETA1, beta2=BETA2)
    opt_disc = Adam(disc_params, lr=LEARNING_RATE, beta1=BETA1, beta2=BETA2)

    # -- 训练 --
    # GAN 训练循环在每一步中交替进行两个阶段：
    #   阶段 1：训练判别器（冻结生成器）
    #   阶段 2：训练生成器（冻结判别器）
    #
    # 这种交替是对抗训练的核心。判别器提高检测伪造的能力，
    # 然后生成器提高制造伪造的能力。
    # 如果两者以相当的速度改进，它们达到纳什均衡，
    # 此时 D(x) = 0.5 对所有 x 成立（无法区分真假）。
    #
    # 路标：生产级 GAN 通常每个 G 步训练 D 更多步（例如 5:1）
    # 以保持 D 领先于 G。我们为简单起见使用 1:1。

    print(f"训练 {NUM_STEPS} 步（批大小 {BATCH_SIZE}）...")
    print()

    collapse_detected_at = -1

    for step in range(NUM_STEPS):

        # --- 阶段 1：训练判别器 ---
        # 目标：最大化 log(D(x_real)) + log(1 - D(G(z)))
        # D 学习对真实数据输出 1，对生成数据输出 0。

        opt_disc.zero_grad()

        # 采样真实数据批次
        real_batch = random.choices(data, k=BATCH_SIZE)

        # 对真实数据进行前向传播
        d_real_scores = [disc.forward(scale_point(point)) for point in real_batch]

        # 生成伪造数据（从生成器图中分离——我们只想要 D 的梯度）
        noise_batch = sample_noise(BATCH_SIZE, NOISE_DIM)
        fake_points_raw = [gen.forward(z) for z in noise_batch]
        # 分离：创建新的 Value 节点，数据相同但没有与 G 的图连接。
        # 这确保 backward() 只计算 D 参数的梯度。
        fake_points_detached = [
            [Value(p.data) for p in point] for point in fake_points_raw
        ]

        # 对伪造数据进行前向传播
        d_fake_scores = [disc.forward(point) for point in fake_points_detached]

        # 计算判别器损失并反向传播
        d_loss = discriminator_loss(d_real_scores, d_fake_scores)
        d_loss.backward()
        opt_disc.step()

        # --- 阶段 2：训练生成器 ---
        # 目标：最大化 log(D(G(z)))（非饱和公式）
        # G 学习产生被 D 分类为真实的输出。

        opt_gen.zero_grad()

        # 新的噪声——生成新的伪造数据（这次保持与 G 的图连接）
        noise_batch = sample_noise(BATCH_SIZE, NOISE_DIM)
        fake_points = [gen.forward(z) for z in noise_batch]

        # 将生成的点通过判别器
        # 梯度通过 D 回传到 G——D 的权重不会被更新（opt_gen
        # 只操作 G 的参数），但 D 的计算图提供了教导 G 如何改进的梯度信号。
        d_fake_scores_for_gen = [disc.forward(point) for point in fake_points]

        # 计算生成器损失并反向传播
        g_loss = generator_loss_nonsaturating(d_fake_scores_for_gen)
        g_loss.backward()
        opt_gen.step()

        # 清除在 G 的反向传播过程中累积的判别器梯度。
        # D 的参数参与了 G 的前向传播（计算 D(G(z))），
        # 因此它们收到了梯度。清除它们以防止下一个 D 训练阶段中的
        # 陈旧梯度累积。
        opt_disc.zero_grad()

        # --- 诊断信息 ---
        if (step + 1) % 300 == 0 or step == 0:
            # 判别器在真实和伪造数据上的平均输出
            mean_d_real = sum(s.data for s in d_real_scores) / len(d_real_scores)
            mean_d_fake = sum(s.data for s in d_fake_scores) / len(d_fake_scores)

            print(f"  步骤 {step + 1:>5}/{NUM_STEPS}  "
                  f"D_loss: {d_loss.data:>7.4f}  G_loss: {g_loss.data:>7.4f}  "
                  f"D(real): {mean_d_real:.3f}  D(fake): {mean_d_fake:.3f}")

            # 检查模式崩溃——复用 G 训练阶段的 fake_points
            check_points = [(p[0].data, p[1].data) for p in fake_points]
            collapsed, std_x, std_y = detect_mode_collapse(check_points)

            if collapsed and collapse_detected_at < 0:
                collapse_detected_at = step + 1
                print(f"    警告：检测到模式崩溃 (std_x={std_x:.4f}, std_y={std_y:.4f})")
                # 路标：生产级 GAN 使用小批量判别 (minibatch discrimination)、
                # 谱归一化 (Miyato et al., 2018) 或 Wasserstein 损失 (Arjovsky et al., 2017)
                # 来对抗模式崩溃。我们继续训练以展示 GAN 能否自然恢复。

    print()
    print("训练完成。")
    print()

    # === 模式崩溃检测 ===

    # 生成最终批次用于评估
    print("正在评估生成器...")
    num_eval = 200
    eval_noise = sample_noise(num_eval, NOISE_DIM)
    generated_points = [
        (gen.forward(z)[0].data, gen.forward(z)[1].data) for z in eval_noise
    ]

    collapsed, gen_std_x, gen_std_y = detect_mode_collapse(generated_points)
    gen_mean_x = sum(p[0] for p in generated_points) / num_eval
    gen_mean_y = sum(p[1] for p in generated_points) / num_eval

    # === 结果与比较 ===

    print()
    print("=" * 70)
    print("结果")
    print("=" * 70)
    print()

    print("分布比较（缩放到 [-1, 1] 范围）：")
    print(f"                   真实              生成")
    print(f"  均值 X：    {real_mean_x:>10.4f}         {gen_mean_x:>10.4f}")
    print(f"  均值 Y：    {real_mean_y:>10.4f}         {gen_mean_y:>10.4f}")
    print(f"  标准差 X：  {real_std_x:>10.4f}         {gen_std_x:>10.4f}")
    print(f"  标准差 Y：  {real_std_y:>10.4f}         {gen_std_y:>10.4f}")
    print()

    # 质量指标
    mean_x_zscore = abs(gen_mean_x - real_mean_x) / real_std_x if real_std_x > 0 else 0
    mean_y_zscore = abs(gen_mean_y - real_mean_y) / real_std_y if real_std_y > 0 else 0
    std_x_ratio = gen_std_x / real_std_x if real_std_x > 0 else 0
    std_y_ratio = gen_std_y / real_std_y if real_std_y > 0 else 0

    print("质量指标：")
    print(f"  均值偏移（以标准差为单位）：X={mean_x_zscore:.2f}sigma  Y={mean_y_zscore:.2f}sigma")
    print(f"  标准差比值（生成/真实）：   X={std_x_ratio:.2f}  Y={std_y_ratio:.2f}")
    print()

    if collapsed:
        print("状态：检测到模式崩溃——生成器产生低多样性输出。")
        print(f"  生成标准差 ({gen_std_x:.4f}, {gen_std_y:.4f}) 低于阈值 (0.05)。")
        if collapse_detected_at > 0:
            print(f"  首次在步骤 {collapse_detected_at} 检测到。")
    else:
        # 检查分布是否大致匹配
        good_mean = mean_x_zscore < 1.0 and mean_y_zscore < 1.0
        good_std = 0.3 < std_x_ratio < 3.0 and 0.3 < std_y_ratio < 3.0

        if good_mean and good_std:
            print("状态：生成分布与真实数据近似匹配。")
        else:
            print("状态：生成分布与真实数据不同。")
            print("  GAN 训练以不稳定著称——结果随超参数、")
            print("  初始化和训练时长而变化。")

    print()

    # 判别器均衡检查
    eval_real = random.choices(data, k=100)
    d_real_final = [disc.forward(scale_point(p)).data for p in eval_real]
    eval_fake_noise = sample_noise(100, NOISE_DIM)
    d_fake_final = [disc.forward(gen.forward(z)).data for z in eval_fake_noise]
    mean_d_real_final = sum(d_real_final) / len(d_real_final)
    mean_d_fake_final = sum(d_fake_final) / len(d_fake_final)

    print("判别器均衡：")
    print(f"  D(real) = {mean_d_real_final:.4f}  （理想值：纳什均衡时为 0.5）")
    print(f"  D(fake) = {mean_d_fake_final:.4f}  （理想值：纳什均衡时为 0.5）")
    if abs(mean_d_real_final - 0.5) < 0.2 and abs(mean_d_fake_final - 0.5) < 0.2:
        print("  接近均衡——判别器无法可靠地区分真实与伪造。")
    elif mean_d_real_final > 0.8 and mean_d_fake_final < 0.2:
        print("  判别器占优——生成器尚未收敛（Convergence）。")
    elif mean_d_fake_final > 0.8:
        print("  生成器占优——可能表明训练不稳定。")
    print()

    print("=" * 70)
    print("算法完成")
    print("=" * 70)
    print()
    print("刚才发生了什么：")
    print("  1. 生成了一条 2D 螺旋线（与 microdiffusion.py 相同）")
    print("  2. 训练了一个生成器将随机噪声映射为 2D 点")
    print("  3. 训练了一个判别器区分真实与生成的点")
    print("  4. 两个网络进行极小极大博弈，直到（理想情况下）达到均衡")
    print()
    print("生成模型三部曲：")
    print("  - 扩散 (microdiffusion.py)：学习去噪——迭代式精炼")
    print("  - VAE (microvae.py)：学习潜空间——编码然后解码")
    print("  - GAN（本文件）：通过对抗竞争学习——欺骗判别器")
    print()
    print("映射到生产级 GAN（StyleGAN、BigGAN）：")
    print("  - 2D 坐标 -> 高分辨率图像 (1024x1024)")
    print("  - 约 500 参数的 MLP -> 数百万参数的卷积网络")
    print("  - 原始极小极大 -> Wasserstein 损失、谱归一化、")
    print("    渐进式增长、风格混合、截断技巧")
    print("  - 对抗博弈是相同的。网络规模不同。")
