"""
图像如何从噪声中浮现——Stable Diffusion 背后的去噪扩散（Diffusion）算法，
在 2D 螺旋线上演示。训练模型预测噪声，然后迭代去除噪声，
从纯随机性中生成新样本。
"""
# 参考文献：Ho et al., "Denoising Diffusion Probabilistic Models" (2020).
# https://arxiv.org/abs/2006.11239
# 这个 2D 实现保留了 Stable Diffusion 中使用的完全一致的 DDPM 算法，
# 只是将十亿参数的 U-Net 处理图像的规模缩小到约 1000 参数的 MLP 处理点云。

from __future__ import annotations

import math
import random

random.seed(42)


# === 常量 ===

# 扩散过程超参数
T = 100  # 扩散时间步数——生产模型使用 1000，但 100 步足以演示算法
# 而不产生过长的运行时间
BETA_START = 0.0001  # 初始噪声水平（非常小）
BETA_END = 0.02  # 最终噪声水平（中等程度的破坏）
# 为什么使用线性调度：最简单的选项；余弦调度可以改善质量但增加复杂性。
# 线性调度足以教授核心算法。

# 模型架构
HIDDEN_DIM = 64  # MLP 隐藏层大小（总共约 1000 个参数）
TIME_EMB_DIM = 32  # 正弦时间步嵌入（Embedding）维度

# 训练
NUM_EPOCHS = 8000  # 训练迭代次数（每次处理一个随机的 (x0, t) 对）
# 8000 次更新对应 6400 个参数，约每参数 1.25 次更新——
# 对于平滑的 2D 螺旋线已足够。生产级 DDPM 训练数百万次更新。
LEARNING_RATE = 0.001  # Adam 学习率
NUM_SAMPLES = 800  # 训练数据点数（2D 螺旋线）

# 推理（Inference）
NUM_GENERATED = 500  # 用于统计的生成样本数


# === 合成数据生成 ===

def generate_spiral(num_points: int) -> list[tuple[float, float]]:
    """生成用于训练的 2D 螺旋线点云。

    螺旋线的半径随角度线性增长，创建一个非平凡分布，
    便于通过统计量进行视觉验证（均值接近原点，方差有界）。
    这可以测试模型是否学到了结构，而不仅仅是记住高斯分布。
    """
    points = []
    for i in range(num_points):
        # 参数化螺旋线：r = theta / (2*pi)，每单位半径一圈
        theta = (i / num_points) * 4 * math.pi  # 2 圈完整旋转
        r = theta / (2 * math.pi)

        # 转换为笛卡尔坐标
        x = r * math.cos(theta)
        y = r * math.sin(theta)

        # 添加小幅高斯噪声使其更真实（不是完美曲线）
        x += random.gauss(0, 0.05)
        y += random.gauss(0, 0.05)

        points.append((x, y))

    return points


# === 噪声调度 ===

def compute_noise_schedule(t_steps: int, beta_start: float, beta_end: float):
    """为所有时间步预计算噪声调度系数。

    前向扩散过程在每个时间步按以下公式添加高斯噪声：
        q(x_t | x_{t-1}) = N(x_t; sqrt(1 - beta_t) * x_{t-1}, beta_t * I)

    我们预计算 alpha_bar_t = prod(1 - beta_i for i in 1..t)，以便直接
    对任意时间步进行加噪，而无需按顺序逐步应用：
        q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)

    这种闭式跳跃是使扩散模型在训练时可行的关键——
    我们可以在 O(1) 内采样任意时间步，而不必遍历所有前 t-1 个时间步。

    返回：
        betas: 每个时间步的噪声方差（长度 T）
        alphas: 每个时间步的 1 - beta（长度 T）
        alpha_bars: alphas 的累积乘积（长度 T）
        sqrt_alpha_bars: 预计算的 sqrt 用于加噪（长度 T）
        sqrt_one_minus_alpha_bars: 预计算的噪声系数 sqrt（长度 T）
    """
    # 从 beta_start 到 beta_end 的线性插值
    betas = [beta_start + (beta_end - beta_start) * t / (t_steps - 1)
             for t in range(t_steps)]

    alphas = [1.0 - b for b in betas]

    # 累积乘积：alpha_bar_t = alpha_1 * alpha_2 * ... * alpha_t
    alpha_bars = []
    product = 1.0
    for alpha in alphas:
        product *= alpha
        alpha_bars.append(product)

    # 预计算前向过程公式的平方根
    sqrt_alpha_bars = [math.sqrt(ab) for ab in alpha_bars]
    sqrt_one_minus_alpha_bars = [math.sqrt(1.0 - ab) for ab in alpha_bars]

    return betas, alphas, alpha_bars, sqrt_alpha_bars, sqrt_one_minus_alpha_bars


# === 时间步嵌入 ===

def sinusoidal_embedding(t: int, dim: int) -> list[float]:
    """使用正弦位置编码将时间步 t 编码为向量。

    对于维度 i：
        emb[2*i]   = sin(t / 10000^(2*i/dim))
        emb[2*i+1] = cos(t / 10000^(2*i/dim))

    为什么使用正弦编码：为每个时间步提供唯一表示，且相邻步之间平滑插值。
    低频分量（前面的维度）随 t 缓慢变化，高频分量（后面的维度）快速变化——
    这种多尺度编码帮助模型区分相邻时间步。

    与 Transformer 中的位置编码相同 (Vaswani et al., 2017)。
    """
    embedding = []
    for i in range(dim // 2):
        freq = 1.0 / (10000.0 ** (2 * i / dim))
        embedding.append(math.sin(t * freq))
        embedding.append(math.cos(t * freq))
    return embedding


# === 神经网络（手动实现） ===

def relu(x: float) -> float:
    """ReLU 激活函数（Activation Function）：max(0, x)。"""
    return max(0.0, x)


def initialize_weights(input_dim: int, output_dim: int) -> list[list[float]]:
    """使用 Xavier/Glorot 均匀初始化权重（Weight）矩阵。

    Scale = sqrt(6 / (input_dim + output_dim)) 确保方差在各层间大致保持不变，
    防止训练早期梯度消失或爆炸。
    """
    scale = math.sqrt(6.0 / (input_dim + output_dim))
    return [[random.uniform(-scale, scale) for _ in range(output_dim)]
            for _ in range(input_dim)]


def initialize_bias(dim: int) -> list[float]:
    """将偏置（Bias）向量初始化为零。"""
    return [0.0 for _ in range(dim)]


class DenoisingMLP:
    """预测噪声的小型 MLP，输入为 (noisy_data, timestep)。

    架构：
        输入：[x_noisy (2D), t_embedding (TIME_EMB_DIM)] -> 拼接为 (2+TIME_EMB_DIM) 维
        隐藏层 1：(2+TIME_EMB_DIM) -> HIDDEN_DIM, ReLU
        隐藏层 2：HIDDEN_DIM -> HIDDEN_DIM, ReLU
        输出：HIDDEN_DIM -> 2（预测的噪声，无激活函数）

    在生产级扩散模型（Stable Diffusion）中，这个 MLP 被替换为具有数十亿参数、
    注意力层和跳跃连接的 U-Net。但训练目标完全相同：给定 x_t 和 t，预测 epsilon。
    """

    def __init__(self):
        input_dim = 2 + TIME_EMB_DIM

        # 第 1 层：输入 -> 隐藏层
        self.w1 = initialize_weights(input_dim, HIDDEN_DIM)
        self.b1 = initialize_bias(HIDDEN_DIM)

        # 第 2 层：隐藏层 -> 隐藏层
        self.w2 = initialize_weights(HIDDEN_DIM, HIDDEN_DIM)
        self.b2 = initialize_bias(HIDDEN_DIM)

        # 第 3 层：隐藏层 -> 输出（2D 噪声）
        self.w3 = initialize_weights(HIDDEN_DIM, 2)
        self.b3 = initialize_bias(2)

        # Adam 优化器（Optimizer）状态（一阶矩和二阶矩）
        self.m = {'w1': [[0.0]*HIDDEN_DIM for _ in range(input_dim)],
                  'b1': [0.0]*HIDDEN_DIM,
                  'w2': [[0.0]*HIDDEN_DIM for _ in range(HIDDEN_DIM)],
                  'b2': [0.0]*HIDDEN_DIM,
                  'w3': [[0.0]*2 for _ in range(HIDDEN_DIM)],
                  'b3': [0.0]*2}

        self.v = {'w1': [[0.0]*HIDDEN_DIM for _ in range(input_dim)],
                  'b1': [0.0]*HIDDEN_DIM,
                  'w2': [[0.0]*HIDDEN_DIM for _ in range(HIDDEN_DIM)],
                  'b2': [0.0]*HIDDEN_DIM,
                  'w3': [[0.0]*2 for _ in range(HIDDEN_DIM)],
                  'b3': [0.0]*2}

        self.step = 0  # Adam 时间步计数器

    def forward(self, x_noisy: tuple[float, float], t: int) -> tuple[float, float]:
        """前向传播：(带噪点, 时间步) -> 预测的噪声。

        返回中间激活值用于反向传播（Backpropagation）。
        """
        # 拼接带噪数据和时间步嵌入
        t_emb = sinusoidal_embedding(t, TIME_EMB_DIM)
        input_vec = [x_noisy[0], x_noisy[1]] + t_emb

        # 第 1 层
        h1 = [sum(input_vec[i] * self.w1[i][j] for i in range(len(input_vec))) + self.b1[j]
              for j in range(HIDDEN_DIM)]
        h1_relu = [relu(h) for h in h1]

        # 第 2 层
        h2 = [sum(h1_relu[i] * self.w2[i][j] for i in range(HIDDEN_DIM)) + self.b2[j]
              for j in range(HIDDEN_DIM)]
        h2_relu = [relu(h) for h in h2]

        # 第 3 层（输出，无激活函数）
        output = [sum(h2_relu[i] * self.w3[i][j] for i in range(HIDDEN_DIM)) + self.b3[j]
                  for j in range(2)]

        # 缓存用于反向传播
        self.cache = {
            'input': input_vec,
            'h1': h1,
            'h1_relu': h1_relu,
            'h2': h2,
            'h2_relu': h2_relu,
            'output': output
        }

        return tuple(output)

    def backward_and_update(self, grad_output: tuple[float, float], lr: float):
        """反向传播 MSE 梯度并使用 Adam 更新权重。

        手动计算所有层的梯度（Gradient）。在生产中，这由自动求导框架
        （PyTorch、JAX）处理，但手动实现揭示了其机制。
        """
        # 输出层的梯度
        grad_out = list(grad_output)

        # 通过第 3 层反向传播（线性层，无激活函数）
        grad_w3 = [[self.cache['h2_relu'][i] * grad_out[j] for j in range(2)]
                   for i in range(HIDDEN_DIM)]
        grad_b3 = grad_out
        grad_h2_relu = [sum(self.w3[i][j] * grad_out[j] for j in range(2))
                        for i in range(HIDDEN_DIM)]

        # 通过 ReLU 反向传播（输入 <= 0 时导数为 0，否则为 1）
        grad_h2 = [grad_h2_relu[i] if self.cache['h2'][i] > 0 else 0.0
                   for i in range(HIDDEN_DIM)]

        # 通过第 2 层反向传播
        grad_w2 = [[self.cache['h1_relu'][i] * grad_h2[j] for j in range(HIDDEN_DIM)]
                   for i in range(HIDDEN_DIM)]
        grad_b2 = grad_h2
        grad_h1_relu = [sum(self.w2[i][j] * grad_h2[j] for j in range(HIDDEN_DIM))
                        for i in range(HIDDEN_DIM)]

        # 通过 ReLU 反向传播
        grad_h1 = [grad_h1_relu[i] if self.cache['h1'][i] > 0 else 0.0
                   for i in range(HIDDEN_DIM)]

        # 通过第 1 层反向传播
        input_dim = len(self.cache['input'])
        grad_w1 = [[self.cache['input'][i] * grad_h1[j] for j in range(HIDDEN_DIM)]
                   for i in range(input_dim)]
        grad_b1 = grad_h1

        # Adam 更新
        self.step += 1
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        # 使用 Adam 更新每个参数
        def adam_update(param, grad, m, v):
            """对单个参数数组应用 Adam 更新规则。"""
            # 一阶矩（梯度的指数移动平均）
            for i in range(len(param)):
                if isinstance(param[i], list):
                    for j in range(len(param[i])):
                        m[i][j] = beta1 * m[i][j] + (1 - beta1) * grad[i][j]
                        v[i][j] = beta2 * v[i][j] + (1 - beta2) * grad[i][j] ** 2
                        m_hat = m[i][j] / (1 - beta1 ** self.step)
                        v_hat = v[i][j] / (1 - beta2 ** self.step)
                        param[i][j] -= lr * m_hat / (math.sqrt(v_hat) + eps)
                else:
                    m[i] = beta1 * m[i] + (1 - beta1) * grad[i]
                    v[i] = beta2 * v[i] + (1 - beta2) * grad[i] ** 2
                    m_hat = m[i] / (1 - beta1 ** self.step)
                    v_hat = v[i] / (1 - beta2 ** self.step)
                    param[i] -= lr * m_hat / (math.sqrt(v_hat) + eps)

        adam_update(self.w1, grad_w1, self.m['w1'], self.v['w1'])
        adam_update(self.b1, grad_b1, self.m['b1'], self.v['b1'])
        adam_update(self.w2, grad_w2, self.m['w2'], self.v['w2'])
        adam_update(self.b2, grad_b2, self.m['b2'], self.v['b2'])
        adam_update(self.w3, grad_w3, self.m['w3'], self.v['w3'])
        adam_update(self.b3, grad_b3, self.m['b3'], self.v['b3'])


# === 前向扩散过程 ===

def add_noise(x0: tuple[float, float], t: int,
              sqrt_alpha_bars: list[float],
              sqrt_one_minus_alpha_bars: list[float]) -> tuple[tuple[float, float],
                                                                tuple[float, float]]:
    """在时间步 t 对干净数据点 x0 添加噪声。

    数学到代码的映射：
        q(x_t | x_0) = N(x_t; sqrt(alpha_bar_t) * x_0, (1 - alpha_bar_t) * I)
        x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon

    其中 epsilon ~ N(0, I) 是我们采样的噪声。

    为什么这个公式有效：前向过程是一个马尔可夫链，逐步将任何数据分布转换为
    标准高斯分布。经过 T 步后，x_T 近似于 N(0, I)，无论 x_0 是什么。
    sqrt 系数确保方差守恒：Var(x_t) = alpha_bar_t + (1 - alpha_bar_t) = 1。

    返回：
        x_t: 加噪后的数据点
        epsilon: 所添加的噪声（训练的真实标签）
    """
    # 从标准高斯分布采样噪声
    epsilon = (random.gauss(0, 1), random.gauss(0, 1))

    # 应用闭式加噪公式
    coeff_signal = sqrt_alpha_bars[t]
    coeff_noise = sqrt_one_minus_alpha_bars[t]

    x_t = (coeff_signal * x0[0] + coeff_noise * epsilon[0],
           coeff_signal * x0[1] + coeff_noise * epsilon[1])

    return x_t, epsilon


# === 训练 ===

def train(data: list[tuple[float, float]], model: DenoisingMLP,
          betas: list[float], alphas: list[float], alpha_bars: list[float],
          sqrt_alpha_bars: list[float], sqrt_one_minus_alpha_bars: list[float],
          num_epochs: int, lr: float):
    """训练（Training）去噪模型来预测噪声。

    训练循环：
        1. 从训练集中随机采样数据点 x_0
        2. 从 [0, T-1] 中随机采样时间步 t
        3. 采样噪声 epsilon ~ N(0, I)
        4. 计算 x_t = sqrt(alpha_bar_t) * x_0 + sqrt(1 - alpha_bar_t) * epsilon
        5. 预测 epsilon_pred = model(x_t, t)
        6. 损失 = MSE(epsilon_pred, epsilon)
        7. 反向传播并更新权重

    为什么预测噪声而不是干净数据：从经验上看，预测噪声 epsilon 比预测 x_0
    更容易学习。直觉上，噪声更简单（零均值高斯分布），而数据更复杂
    （复杂的螺旋结构）。

    为什么使用 MSE 损失：DDPM 的变分下界推导 (Ho et al., 2020) 表明，
    最小化学习的和真实的逆过程之间的 KL 散度等价于预测噪声和实际噪声
    之间的 MSE。MSE 是最大似然训练的正确损失函数（Loss Function）。
    """
    print(f"训练 {num_epochs} 个轮次（Epoch）...")

    for epoch in range(num_epochs):
        # 随机训练样本
        x0 = random.choice(data)

        # 随机时间步（0 到 T-1）
        t = random.randint(0, T - 1)

        # 使用前向过程添加噪声
        x_t, epsilon_true = add_noise(x0, t, sqrt_alpha_bars, sqrt_one_minus_alpha_bars)

        # 预测噪声
        epsilon_pred = model.forward(x_t, t)

        # MSE 损失
        loss = ((epsilon_pred[0] - epsilon_true[0]) ** 2 +
                (epsilon_pred[1] - epsilon_true[1]) ** 2) / 2

        # MSE 的梯度：d/d(pred) [(pred - true)^2 / 2] = (pred - true)
        grad_loss = (epsilon_pred[0] - epsilon_true[0],
                     epsilon_pred[1] - epsilon_true[1])

        # 反向传播并更新
        model.backward_and_update(grad_loss, lr)

        # 打印进度
        if (epoch + 1) % 500 == 0 or epoch == 0:
            print(f"  轮次 {epoch + 1:>5}/{num_epochs}  损失: {loss:.6f}")


# === 采样（逆过程） ===

def sample(model: DenoisingMLP, betas: list[float], alphas: list[float],
           alpha_bars: list[float]) -> tuple[float, float]:
    """通过迭代地对纯噪声去噪来生成新的 2D 点。

    逆过程（采样）：
        从 x_T ~ N(0, I) 开始
        对于 t = T-1, T-2, ..., 0：
            epsilon_pred = model(x_t, t)
            x_{t-1} = (1 / sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1 - alpha_bar_t)) * epsilon_pred)
                      + sigma_t * z
            其中 t > 0 时 z ~ N(0, I)，t = 0 时 z = 0

    数学到代码的映射（来自 DDPM 论文，公式 11）：
        mean = (1 / sqrt(alpha_t)) * (x_t - (beta_t / sqrt(1 - alpha_bar_t)) * epsilon_pred)
        variance = sigma_t^2 = beta_t（简化版；见下方路标）
        x_{t-1} ~ N(mean, variance)

    路标：完整的 DDPM 逆过程方差更复杂（在 beta_t 和另一个公式之间插值）。
    我们使用 sigma_t = sqrt(beta_t) 简化。这会产生略高方差的样本，
    但保留了核心算法。
    """
    # 从纯噪声开始
    x = (random.gauss(0, 1), random.gauss(0, 1))

    # 从 t = T-1 迭代去噪到 t = 0
    for t in range(T - 1, -1, -1):
        # 预测当前时间步的噪声
        epsilon_pred = model.forward(x, t)

        # 计算 p(x_{t-1} | x_t) 的均值
        coeff = 1.0 / math.sqrt(alphas[t])
        noise_coeff = betas[t] / math.sqrt(1.0 - alpha_bars[t])

        mean_x = coeff * (x[0] - noise_coeff * epsilon_pred[0])
        mean_y = coeff * (x[1] - noise_coeff * epsilon_pred[1])

        # 添加噪声（t=0 时除外，最后一步是确定性的）
        if t > 0:
            sigma = math.sqrt(betas[t])
            z = (random.gauss(0, 1), random.gauss(0, 1))
            x = (mean_x + sigma * z[0], mean_y + sigma * z[1])
        else:
            x = (mean_x, mean_y)

    return x


# === 统计量 ===

def compute_statistics(points: list[tuple[float, float]]) -> dict[str, float]:
    """计算 2D 点云的均值和标准差。"""
    n = len(points)

    mean_x = sum(p[0] for p in points) / n
    mean_y = sum(p[1] for p in points) / n

    var_x = sum((p[0] - mean_x) ** 2 for p in points) / n
    var_y = sum((p[1] - mean_y) ** 2 for p in points) / n

    std_x = math.sqrt(var_x)
    std_y = math.sqrt(var_y)

    return {
        'mean_x': mean_x,
        'mean_y': mean_y,
        'std_x': std_x,
        'std_y': std_y
    }


# === 主程序 ===

if __name__ == "__main__":
    print("=" * 70)
    print("2D 螺旋线上的去噪扩散")
    print("=" * 70)
    print()

    # 生成训练数据
    print("正在生成训练数据...")
    data = generate_spiral(NUM_SAMPLES)
    train_stats = compute_statistics(data)
    print(f"  训练集：{NUM_SAMPLES} 个点")
    print(f"  均值：({train_stats['mean_x']:.4f}, {train_stats['mean_y']:.4f})")
    print(f"  标准差：({train_stats['std_x']:.4f}, {train_stats['std_y']:.4f})")
    print()

    # 预计算噪声调度
    print("正在计算噪声调度...")
    betas, alphas, alpha_bars, sqrt_alpha_bars, sqrt_one_minus_alpha_bars = \
        compute_noise_schedule(T, BETA_START, BETA_END)
    print(f"  时间步数：{T}")
    print(f"  Beta 范围：[{BETA_START:.6f}, {BETA_END:.6f}]")
    print(f"  T-1 时的 Alpha_bar：{alpha_bars[-1]:.6f}")
    print()

    # 初始化模型
    print("正在初始化去噪模型...")
    model = DenoisingMLP()
    print(f"  架构：(2+{TIME_EMB_DIM}) -> {HIDDEN_DIM} -> {HIDDEN_DIM} -> 2")
    print(f"  参数量：~{(2 + TIME_EMB_DIM) * HIDDEN_DIM + HIDDEN_DIM * HIDDEN_DIM + HIDDEN_DIM * 2}")
    print()

    # 训练
    train(data, model, betas, alphas, alpha_bars, sqrt_alpha_bars,
          sqrt_one_minus_alpha_bars, NUM_EPOCHS, LEARNING_RATE)
    print()

    # 生成样本
    print(f"正在从训练好的模型生成 {NUM_GENERATED} 个样本...")
    generated = [sample(model, betas, alphas, alpha_bars)
                 for _ in range(NUM_GENERATED)]
    gen_stats = compute_statistics(generated)
    print(f"  生成集：{NUM_GENERATED} 个点")
    print(f"  均值：({gen_stats['mean_x']:.4f}, {gen_stats['mean_y']:.4f})")
    print(f"  标准差：({gen_stats['std_x']:.4f}, {gen_stats['std_y']:.4f})")
    print()

    # 比较分布
    print("分布比较：")
    print(f"  训练均值：({train_stats['mean_x']:.4f}, {train_stats['mean_y']:.4f})")
    print(f"  生成均值：({gen_stats['mean_x']:.4f}, {gen_stats['mean_y']:.4f})")
    print()
    print(f"  训练标准差：({train_stats['std_x']:.4f}, {train_stats['std_y']:.4f})")
    print(f"  生成标准差：({gen_stats['std_x']:.4f}, {gen_stats['std_y']:.4f})")
    print()

    # 质量指标：比较生成分布与训练分布
    # 对于均值：使用按训练标准差归一化的绝对差异（z 分数），
    # 因为当均值接近零时百分比差异不稳定。
    # 对于标准差：百分比差异是合适的，因为标准差总是正的。
    mean_x_zscore = abs(gen_stats['mean_x'] - train_stats['mean_x']) / train_stats['std_x']
    mean_y_zscore = abs(gen_stats['mean_y'] - train_stats['mean_y']) / train_stats['std_y']
    std_x_diff = abs(gen_stats['std_x'] - train_stats['std_x']) / train_stats['std_x'] * 100
    std_y_diff = abs(gen_stats['std_y'] - train_stats['std_y']) / train_stats['std_y'] * 100

    print("质量指标：")
    print(f"  均值偏移（以标准差为单位）：X={mean_x_zscore:.2f}sigma  Y={mean_y_zscore:.2f}sigma")
    print(f"  标准差差异：   X={std_x_diff:.1f}%  Y={std_y_diff:.1f}%")
    print()

    # 成功：均值偏移 < 0.5 sigma 且标准差在 20% 以内
    success = mean_x_zscore < 0.5 and mean_y_zscore < 0.5 and std_x_diff < 20 and std_y_diff < 20
    if success:
        print("成功：生成分布与训练分布匹配。")
    else:
        print("部分成功：生成分布与训练分布有差异（可能需要更多轮次）。")
    print()

    print("=" * 70)
    print("算法完成")
    print("=" * 70)
    print()
    print("刚才发生了什么：")
    print("  1. 生成了一条 2D 螺旋线（非平凡分布）")
    print("  2. 训练了一个小型 MLP 来预测每个扩散时间步的噪声")
    print("  3. 通过从随机噪声开始并迭代地去除预测的噪声")
    print("     （共 T 步），采样生成新的点")
    print()
    print("映射到图像扩散（Stable Diffusion、DALL-E）：")
    print("  - 2D 坐标 (x, y) -> RGB 像素值 (R, G, B)")
    print("  - 约 1000 参数的 MLP -> 约 10 亿参数的带注意力机制的 U-Net")
    print("  - 800 个训练点 -> 数亿张图像")
    print("  - (x,y) 上的高斯噪声 -> (R,G,B) 上的高斯噪声")
    print()
    print("算法完全相同。规模不同。")
    print("这就是所有现代图像生成模型的工作原理。")
