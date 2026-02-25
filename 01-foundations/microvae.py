"""
如何学习数据的压缩生成表示——重参数化技巧揭秘，纯 Python 实现，零依赖。
"""
# 参考文献：Kingma & Welling, "Auto-Encoding Variational Bayes" (2013).
# https://arxiv.org/abs/1312.6114
# 重参数化技巧（z = μ + σ * ε）是使 VAE（变分自编码器）可训练的核心贡献——
# 在此之前，采样操作会阻断梯度流动。

from __future__ import annotations

import math
import random

random.seed(42)


# === 常量 ===

LATENT_DIM = 2          # 潜空间（Latent Space） z 的大小。2D 便于直观理解。
HIDDEN_DIM = 16         # 编码器（Encoder）和解码器（Decoder） MLP 的隐藏层大小。
LEARNING_RATE = 0.001   # Adam 学习率（Learning Rate）。
BETA = 1.0              # ELBO 中的 KL 权重。β=1 是标准 VAE，β>1 鼓励解耦表示。
NUM_EPOCHS = 1000       # 训练迭代次数。
BATCH_SIZE = 16         # 随机梯度下降（SGD）的小批量大小。

# 路标：生产级 VAE 对图像使用卷积编码器/解码器。这个在 2D 数据上的 MLP
# 展示了相同的原理（ELBO、重参数化、潜空间插值），复杂度仅为 1%。
# 算法完全相同——扩展到像素级时只是编码器/解码器架构发生变化。


# === 合成数据生成 ===

def generate_data(n_points: int = 800) -> list[list[float]]:
    """生成用于训练的 2D 高斯混合分布。

    我们创建 4 个不同位置的聚类，使 VAE 有值得学习的有趣结构。
    单个高斯分布会过于简单（VAE 可以直接学到均值/方差）。
    多个模式迫使潜空间进行有意义的组织。
    """
    # 四个聚类中心在 2D 空间中，大致排列成正方形。
    centers = [
        [-2.0, -2.0],
        [-2.0, 2.0],
        [2.0, -2.0],
        [2.0, 2.0],
    ]
    variance = 0.3  # 较小的方差使聚类清晰但不完全分离。

    data = []
    for _ in range(n_points):
        # 随机选择一个聚类，然后从 N(center, variance) 中采样。
        center = random.choice(centers)
        x = random.gauss(center[0], math.sqrt(variance))
        y = random.gauss(center[1], math.sqrt(variance))
        data.append([x, y])

    return data


# === MLP 工具函数 ===
# 我们使用普通 float 数组（而非 Value 自动求导类），因为使用标量自动求导的
# VAE 训练会超过 7 分钟的运行时限制。手动梯度计算在满足运行时约束的同时
# 保持核心 VAE 算法的可见性。

def matrix_multiply(a: list[list[float]], b: list[float]) -> list[float]:
    """矩阵 a (m×n) 乘以向量 b (n,) 得到向量 (m,)。"""
    return [sum(a[i][j] * b[j] for j in range(len(b))) for i in range(len(a))]


def relu(x: list[float]) -> list[float]:
    """ReLU 激活函数：逐元素 max(0, x)。"""
    return [max(0.0, val) for val in x]


def relu_grad(x: list[float]) -> list[float]:
    """ReLU 的梯度：x > 0 时为 1，否则为 0。"""
    return [1.0 if val > 0 else 0.0 for val in x]


def add_bias(x: list[float], b: list[float]) -> list[float]:
    """将偏置向量 b 逐元素加到 x 上。"""
    return [x[i] + b[i] for i in range(len(x))]


def init_weights(rows: int, cols: int) -> list[list[float]]:
    """使用 Xavier/Glorot 初始化权重。

    按 sqrt(2 / (rows + cols)) 缩放以获得稳定的梯度。没有这个，
    深层网络会遭受激活值的消失/爆炸问题。
    """
    scale = math.sqrt(2.0 / (rows + cols))
    return [[random.gauss(0, scale) for _ in range(cols)] for _ in range(rows)]


def init_bias(size: int) -> list[float]:
    """将偏置初始化为零（标准做法）。"""
    return [0.0 for _ in range(size)]


# === 编码器 MLP ===

def encoder_forward(
    x: list[float],
    w1: list[list[float]],
    b1: list[float],
    w_mean: list[list[float]],
    b_mean: list[float],
    w_logvar: list[list[float]],
    b_logvar: list[float],
) -> tuple[list[float], list[float], list[float]]:
    """编码器：输入 (2D) → 隐藏层 (ReLU) → 潜空间中的 (mean, log_var)。

    为什么有两个输出头（mean 和 log_var）？编码器将近似后验 q(z|x) 参数化为
    高斯分布。我们不直接输出方差 σ²，而是输出 log(σ²)，原因是：
    - 方差必须为正，但网络输出无约束
    - 优化 log_var 避免了数值问题（exp 总是正的）
    - 这是变分推断中的标准参数化

    返回：(hidden_state, mean, log_var)，其中 mean 和 log_var 的形状都是 (latent_dim,)
    """
    # 输入 → 带 ReLU 激活的隐藏层
    hidden = relu(add_bias(matrix_multiply(w1, x), b1))

    # 隐藏层 → 潜分布的均值（无约束）
    mean = add_bias(matrix_multiply(w_mean, hidden), b_mean)

    # 隐藏层 → 潜分布的对数方差（无约束）
    # 计算重参数化技巧时我们会对此取指数，所以 log_var 可以是任意实数，
    # 而 exp(0.5 * log_var) = σ 将是正的。
    log_var = add_bias(matrix_multiply(w_logvar, hidden), b_logvar)

    return hidden, mean, log_var


# === 重参数化技巧 ===
# 这是本脚本的核心教学要点。其他一切都是辅助机制；
# 这一个函数就是使 VAE 可训练的关键。

def reparameterize(mean: list[float], log_var: list[float]) -> list[float]:
    """通过重参数化技巧从 q(z|x) 中采样 z。

    核心洞见——为什么它有效：

    我们想要采样 z ~ N(μ, σ²)，其中 μ = encoder_mean(x)，σ² = exp(encoder_log_var(x))。
    朴素的做法是：
        z = random.gauss(mean, sigma)

    但这会破坏梯度流动。随机性阻断了反向传播（Backpropagation）——梯度无法通过
    采样操作流动，因为"采样一个随机数"的导数是未定义的。

    重参数化技巧解决了这个问题：
        ε ~ N(0,1)                    # 从标准正态分布采样（无参数）
        σ = exp(0.5 * log_var)        # log_var 的确定性函数
        z = μ + σ * ε                 # μ、log_var 和外部 ε 的确定性函数

    现在随机性 (ε) 在计算图外部。梯度通过 μ 和 log_var（它们是确定性的网络输出）
    流动，但不通过 ε 流动。这使得采样操作变得可微分。

    数学到代码的映射：
        μ: mean（编码器输出）
        log(σ²): log_var（编码器输出）
        σ: exp(0.5 * log_var)
        ε: epsilon（外部采样）
        z: mean + sigma * epsilon

    在 Kingma & Welling (2013) 之前，人们使用 REINFORCE 风格的梯度估计器，
    这种方法方差更高，需要更多的采样。重参数化技巧使 VAE 变得实用。
    """
    epsilon = [random.gauss(0, 1) for _ in range(len(mean))]

    # σ = exp(0.5 * log_var)。我们使用 0.5 * log_var 而不是 log_var，
    # 因为 log_var = log(σ²)，所以 0.5 * log_var = log(σ)。
    sigma = [math.exp(0.5 * lv) for lv in log_var]

    # z = μ + σ * ε
    z = [mean[i] + sigma[i] * epsilon[i] for i in range(len(mean))]

    return z


# === 解码器 MLP ===

def decoder_forward(
    z: list[float],
    w1: list[list[float]],
    b1: list[float],
    w2: list[list[float]],
    b2: list[float],
) -> tuple[list[float], list[float]]:
    """解码器：潜变量 z → 隐藏层 (ReLU) → 重建输出 (2D)。

    返回：(hidden_state, output)，其中 output 是重建的 2D 点。
    """
    # 潜变量 → 带 ReLU 激活的隐藏层
    hidden = relu(add_bias(matrix_multiply(w1, z), b1))

    # 隐藏层 → 输出（2D 重建点，无激活函数）
    # 我们不应用激活函数，因为数据是无约束的（可以是负数）。
    output = add_bias(matrix_multiply(w2, hidden), b2)

    return hidden, output


# === ELBO 损失 ===

def compute_loss(
    x: list[float],
    mean: list[float],
    log_var: list[float],
    x_recon: list[float],
    beta: float,
) -> tuple[float, float, float]:
    """计算证据下界 (ELBO) 损失（Loss）。

    ELBO = 重建损失 + β * KL 散度

    为什么使用这个损失函数：
    VAE 最大化数据的对数似然 log p(x)。我们无法直接计算它，
    所以转而最大化一个下界 (ELBO)。最大化 ELBO ≈ 最大化 log p(x)。

    ELBO 分解为两项：
    1. 重建损失：解码器从 z 重建 x 的质量
       我们使用 MSE（均方误差）：||x - decoder(z)||²
    2. KL 散度：q(z|x) 与先验 p(z) = N(0,I) 的差异
       这正则化潜空间使其平滑且连续。

    为什么用 KL 散度？它迫使潜空间具有良好的性质：
    - 均值接近 0，方差接近 1（匹配先验）
    - 相邻 z 值之间平滑过渡
    - 推理时可以从 N(0,I) 采样并解码生成新数据

    没有 KL 正则化，编码器会学到任意的、不连续的映射
    （例如，聚类 1 → z=[100,0]，聚类 2 → z=[-50,200]），
    解码器会过拟合。潜空间将无法用于生成，因为从 N(0,1) 的
    随机采样会解码成无意义的结果。
    """
    # 重建损失：输入与重建输出之间的 MSE
    reconstruction_loss = sum((x[i] - x_recon[i]) ** 2 for i in range(len(x)))

    # KL 散度 KL(q(z|x) || p(z))，对角高斯分布。
    # 当 q 和 p 都是高斯分布时，KL 有闭式解（无需采样）：
    #   KL(N(μ, σ²) || N(0,I)) = 0.5 * sum(1 + log(σ²) - μ² - σ²)
    #                           = 0.5 * sum(1 + log_var - mean² - exp(log_var))
    #
    # 数学到代码的映射：
    #   μ: mean
    #   σ²: exp(log_var)
    #   log(σ²): log_var
    #
    # 为什么有闭式解：两个分布都是高斯分布，两个高斯之间的 KL 是解析的
    # （无需计算积分）。
    #
    # KL 裁剪：我们将 log_var 裁剪到 [-5, 5] 以防止 exp(log_var) 爆炸。
    # exp(5) = 148（合理的方差）；exp(10) = 22,026（KL 爆炸且梯度消失）。
    # 不裁剪的话，编码器可能输出极端的 log_var 值，导致数值不稳定。
    kl_loss = 0.0
    for i in range(len(mean)):
        # 裁剪 log_var 以防止数值爆炸
        clamped_lv = max(min(log_var[i], 5.0), -5.0)
        kl_loss += 1.0 + clamped_lv - mean[i] ** 2 - math.exp(clamped_lv)
    kl_loss = -0.5 * kl_loss  # 取负是因为公式推导中带有负号

    # 总 ELBO 损失（我们最小化负 ELBO，等价于最大化 ELBO）
    # β 加权：β=1 是标准 VAE。β>1（β-VAE）通过更重地惩罚 KL 来鼓励解耦表示，
    # 以重建质量换取潜空间结构。β<1 强调重建而牺牲潜空间的整洁性。
    total_loss = reconstruction_loss + beta * kl_loss

    return total_loss, reconstruction_loss, kl_loss


# === 手动梯度计算 ===

def backward_and_update(
    x: list[float],
    mean: list[float],
    log_var: list[float],
    z: list[float],
    x_recon: list[float],
    enc_hidden: list[float],
    dec_hidden: list[float],
    # 编码器权重
    enc_w1: list[list[float]],
    enc_b1: list[float],
    enc_w_mean: list[list[float]],
    enc_b_mean: list[float],
    enc_w_logvar: list[list[float]],
    enc_b_logvar: list[float],
    # 解码器权重
    dec_w1: list[list[float]],
    dec_b1: list[float],
    dec_w2: list[list[float]],
    dec_b2: list[float],
    # Adam 矩
    m_enc_w1: list[list[float]],
    v_enc_w1: list[list[float]],
    m_enc_b1: list[float],
    v_enc_b1: list[float],
    m_enc_w_mean: list[list[float]],
    v_enc_w_mean: list[list[float]],
    m_enc_b_mean: list[float],
    v_enc_b_mean: list[float],
    m_enc_w_logvar: list[list[float]],
    v_enc_w_logvar: list[list[float]],
    m_enc_b_logvar: list[float],
    v_enc_b_logvar: list[float],
    m_dec_w1: list[list[float]],
    v_dec_w1: list[list[float]],
    m_dec_b1: list[float],
    v_dec_b1: list[float],
    m_dec_w2: list[list[float]],
    v_dec_w2: list[list[float]],
    m_dec_b2: list[float],
    v_dec_b2: list[float],
    lr: float,
    beta: float,
) -> None:
    """计算梯度并使用 Adam 优化器更新参数。

    这个函数故意很长——它展示了从重建损失和 KL 散度通过解码器、重参数化和
    编码器的完整梯度流动。重参数化技巧的梯度是关键洞见。
    """
    # --- 重建损失对重建输出的梯度 ---
    # d(MSE)/d(x_recon) = 2 * (x_recon - x)
    grad_recon = [2.0 * (x_recon[i] - x[i]) for i in range(len(x))]

    # --- 反向传播通过解码器 ---
    # 解码器输出层：x_recon = dec_w2 @ dec_hidden + dec_b2
    grad_dec_b2 = grad_recon[:]
    grad_dec_w2 = [[grad_recon[i] * dec_hidden[j] for j in range(len(dec_hidden))]
                   for i in range(len(grad_recon))]
    grad_dec_hidden = [sum(dec_w2[i][j] * grad_recon[i] for i in range(len(grad_recon)))
                       for j in range(len(dec_hidden))]

    # 解码器隐藏层：dec_hidden = ReLU(dec_w1 @ z + dec_b1)
    grad_dec_hidden = [grad_dec_hidden[i] * relu_grad([dec_hidden[i]])[0]
                       for i in range(len(grad_dec_hidden))]
    grad_dec_b1 = grad_dec_hidden[:]
    grad_dec_w1 = [[grad_dec_hidden[i] * z[j] for j in range(len(z))]
                   for i in range(len(grad_dec_hidden))]
    grad_z_recon = [sum(dec_w1[i][j] * grad_dec_hidden[i] for i in range(len(grad_dec_hidden)))
                    for j in range(len(z))]

    # --- KL 散度对 mean 和 log_var 的梯度 ---
    # KL = -0.5 * sum(1 + log_var - mean² - exp(log_var))
    # d(KL)/d(mean) = -0.5 * (-2 * mean) = mean
    # d(KL)/d(log_var) = -0.5 * (1 - exp(log_var))
    grad_mean_kl = [beta * mean[i] for i in range(len(mean))]
    grad_logvar_kl = [beta * -0.5 * (1.0 - math.exp(max(min(log_var[i], 5.0), -5.0)))
                      for i in range(len(log_var))]

    # --- 通过重参数化技巧的梯度 ---
    # z = mean + exp(0.5 * log_var) * epsilon
    # d(loss)/d(mean) = d(loss)/d(z) * d(z)/d(mean) + d(KL)/d(mean)
    #                 = d(loss)/d(z) * 1 + d(KL)/d(mean)
    # d(loss)/d(log_var) = d(loss)/d(z) * d(z)/d(log_var) + d(KL)/d(log_var)
    #                    = d(loss)/d(z) * (0.5 * exp(0.5*log_var) * epsilon) + d(KL)/d(log_var)
    epsilon = [(z[i] - mean[i]) / (math.exp(0.5 * log_var[i]) + 1e-10) for i in range(len(z))]

    grad_mean = [grad_z_recon[i] + grad_mean_kl[i] for i in range(len(mean))]
    grad_logvar = [grad_z_recon[i] * 0.5 * math.exp(0.5 * log_var[i]) * epsilon[i] + grad_logvar_kl[i]
                   for i in range(len(log_var))]

    # --- 反向传播通过编码器 ---
    # 编码器 mean 头：mean = enc_w_mean @ enc_hidden + enc_b_mean
    grad_enc_b_mean = grad_mean[:]
    grad_enc_w_mean = [[grad_mean[i] * enc_hidden[j] for j in range(len(enc_hidden))]
                       for i in range(len(grad_mean))]
    grad_enc_hidden_mean = [sum(enc_w_mean[i][j] * grad_mean[i] for i in range(len(grad_mean)))
                            for j in range(len(enc_hidden))]

    # 编码器 log_var 头：log_var = enc_w_logvar @ enc_hidden + enc_b_logvar
    grad_enc_b_logvar = grad_logvar[:]
    grad_enc_w_logvar = [[grad_logvar[i] * enc_hidden[j] for j in range(len(enc_hidden))]
                         for i in range(len(grad_logvar))]
    grad_enc_hidden_logvar = [sum(enc_w_logvar[i][j] * grad_logvar[i] for i in range(len(grad_logvar)))
                              for j in range(len(enc_hidden))]

    # 合并来自两个头的梯度
    grad_enc_hidden = [grad_enc_hidden_mean[i] + grad_enc_hidden_logvar[i]
                       for i in range(len(enc_hidden))]

    # 编码器隐藏层：enc_hidden = ReLU(enc_w1 @ x + enc_b1)
    grad_enc_hidden = [grad_enc_hidden[i] * relu_grad([enc_hidden[i]])[0]
                       for i in range(len(grad_enc_hidden))]
    grad_enc_b1 = grad_enc_hidden[:]
    grad_enc_w1 = [[grad_enc_hidden[i] * x[j] for j in range(len(x))]
                   for i in range(len(grad_enc_hidden))]

    # --- Adam 更新 ---
    # Adam：使用一阶矩和二阶矩估计的自适应逐参数学习率。
    # m_t = β₁ * m_{t-1} + (1 - β₁) * g_t
    # v_t = β₂ * v_{t-1} + (1 - β₂) * g_t²
    # θ_t = θ_{t-1} - α * m_t / (sqrt(v_t) + ε)
    #
    # ε 防止当 v（二阶矩）接近零时除以零。
    # 标准超参数：β₁=0.9, β₂=0.999, ε=1e-8（与 PyTorch/TensorFlow 一致）。
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # 使用 Adam 更新单个参数的辅助函数
    def adam_update(param, grad, m, v):
        for i in range(len(param)):
            if isinstance(param[i], list):  # 权重矩阵
                for j in range(len(param[i])):
                    m[i][j] = beta1 * m[i][j] + (1 - beta1) * grad[i][j]
                    v[i][j] = beta2 * v[i][j] + (1 - beta2) * grad[i][j] ** 2
                    param[i][j] -= lr * m[i][j] / (math.sqrt(v[i][j]) + eps)
            else:  # 偏置向量
                m[i] = beta1 * m[i] + (1 - beta1) * grad[i]
                v[i] = beta2 * v[i] + (1 - beta2) * grad[i] ** 2
                param[i] -= lr * m[i] / (math.sqrt(v[i]) + eps)

    # 更新编码器参数
    adam_update(enc_w1, grad_enc_w1, m_enc_w1, v_enc_w1)
    adam_update(enc_b1, grad_enc_b1, m_enc_b1, v_enc_b1)
    adam_update(enc_w_mean, grad_enc_w_mean, m_enc_w_mean, v_enc_w_mean)
    adam_update(enc_b_mean, grad_enc_b_mean, m_enc_b_mean, v_enc_b_mean)
    adam_update(enc_w_logvar, grad_enc_w_logvar, m_enc_w_logvar, v_enc_w_logvar)
    adam_update(enc_b_logvar, grad_enc_b_logvar, m_enc_b_logvar, v_enc_b_logvar)

    # 更新解码器参数
    adam_update(dec_w1, grad_dec_w1, m_dec_w1, v_dec_w1)
    adam_update(dec_b1, grad_dec_b1, m_dec_b1, v_dec_b1)
    adam_update(dec_w2, grad_dec_w2, m_dec_w2, v_dec_w2)
    adam_update(dec_b2, grad_dec_b2, m_dec_b2, v_dec_b2)


# === 训练循环 ===

if __name__ == "__main__":
    print("正在生成合成 2D 数据（4 个高斯混合分布）...")
    data = generate_data()
    print(f"已生成 {len(data)} 个 2D 点\n")

    # 初始化编码器权重
    enc_w1 = init_weights(HIDDEN_DIM, 2)          # 2D 输入 → 隐藏层
    enc_b1 = init_bias(HIDDEN_DIM)
    enc_w_mean = init_weights(LATENT_DIM, HIDDEN_DIM)  # 隐藏层 → mean
    enc_b_mean = init_bias(LATENT_DIM)
    enc_w_logvar = init_weights(LATENT_DIM, HIDDEN_DIM)  # 隐藏层 → log_var
    enc_b_logvar = init_bias(LATENT_DIM)

    # 初始化解码器权重
    dec_w1 = init_weights(HIDDEN_DIM, LATENT_DIM)  # 潜变量 → 隐藏层
    dec_b1 = init_bias(HIDDEN_DIM)
    dec_w2 = init_weights(2, HIDDEN_DIM)          # 隐藏层 → 2D 输出
    dec_b2 = init_bias(2)

    # 初始化 Adam 矩缓冲区（全零）
    def init_moments_like(shape):
        if isinstance(shape[0], list):  # 矩阵
            return [[0.0 for _ in range(len(shape[0]))] for _ in range(len(shape))]
        else:  # 向量
            return [0.0 for _ in range(len(shape))]

    m_enc_w1, v_enc_w1 = init_moments_like(enc_w1), init_moments_like(enc_w1)
    m_enc_b1, v_enc_b1 = init_moments_like(enc_b1), init_moments_like(enc_b1)
    m_enc_w_mean, v_enc_w_mean = init_moments_like(enc_w_mean), init_moments_like(enc_w_mean)
    m_enc_b_mean, v_enc_b_mean = init_moments_like(enc_b_mean), init_moments_like(enc_b_mean)
    m_enc_w_logvar, v_enc_w_logvar = init_moments_like(enc_w_logvar), init_moments_like(enc_w_logvar)
    m_enc_b_logvar, v_enc_b_logvar = init_moments_like(enc_b_logvar), init_moments_like(enc_b_logvar)

    m_dec_w1, v_dec_w1 = init_moments_like(dec_w1), init_moments_like(dec_w1)
    m_dec_b1, v_dec_b1 = init_moments_like(dec_b1), init_moments_like(dec_b1)
    m_dec_w2, v_dec_w2 = init_moments_like(dec_w2), init_moments_like(dec_w2)
    m_dec_b2, v_dec_b2 = init_moments_like(dec_b2), init_moments_like(dec_b2)

    print("正在训练 VAE...")
    print(f"{'轮次':<8} {'总损失':<12} {'重建损失':<12} {'KL 损失':<12}")
    print("-" * 48)

    for epoch in range(NUM_EPOCHS):
        # 为随机梯度下降打乱数据
        random.shuffle(data)

        epoch_total_loss = 0.0
        epoch_recon_loss = 0.0
        epoch_kl_loss = 0.0

        # 按小批量处理数据
        for i in range(0, len(data), BATCH_SIZE):
            batch = data[i : i + BATCH_SIZE]

            batch_total_loss = 0.0
            batch_recon_loss = 0.0
            batch_kl_loss = 0.0

            for x in batch:
                # 前向传播
                enc_hidden, mean, log_var = encoder_forward(
                    x, enc_w1, enc_b1, enc_w_mean, enc_b_mean, enc_w_logvar, enc_b_logvar
                )
                z = reparameterize(mean, log_var)
                dec_hidden, x_recon = decoder_forward(z, dec_w1, dec_b1, dec_w2, dec_b2)

                # 计算损失
                total_loss, recon_loss, kl_loss = compute_loss(x, mean, log_var, x_recon, BETA)

                batch_total_loss += total_loss
                batch_recon_loss += recon_loss
                batch_kl_loss += kl_loss

                # 反向传播与更新
                backward_and_update(
                    x, mean, log_var, z, x_recon, enc_hidden, dec_hidden,
                    enc_w1, enc_b1, enc_w_mean, enc_b_mean, enc_w_logvar, enc_b_logvar,
                    dec_w1, dec_b1, dec_w2, dec_b2,
                    m_enc_w1, v_enc_w1, m_enc_b1, v_enc_b1,
                    m_enc_w_mean, v_enc_w_mean, m_enc_b_mean, v_enc_b_mean,
                    m_enc_w_logvar, v_enc_w_logvar, m_enc_b_logvar, v_enc_b_logvar,
                    m_dec_w1, v_dec_w1, m_dec_b1, v_dec_b1,
                    m_dec_w2, v_dec_w2, m_dec_b2, v_dec_b2,
                    LEARNING_RATE, BETA,
                )

            # 批次平均损失
            batch_total_loss /= len(batch)
            batch_recon_loss /= len(batch)
            batch_kl_loss /= len(batch)

            epoch_total_loss += batch_total_loss
            epoch_recon_loss += batch_recon_loss
            epoch_kl_loss += batch_kl_loss

        # 所有批次的平均损失
        num_batches = (len(data) + BATCH_SIZE - 1) // BATCH_SIZE
        epoch_total_loss /= num_batches
        epoch_recon_loss /= num_batches
        epoch_kl_loss /= num_batches

        # 每 100 轮打印进度
        if (epoch + 1) % 100 == 0 or epoch == 0:
            print(f"{epoch + 1:<8} {epoch_total_loss:<12.4f} {epoch_recon_loss:<12.4f} {epoch_kl_loss:<12.4f}")

    print("\n训练完成\n")

    # === 推理演示 ===

    print("=" * 60)
    print("推理：潜空间插值")
    print("=" * 60)
    print("编码两个数据点，在潜空间中插值，解码。\n")

    # 从不同聚类中选取两个点
    point_a = data[0]      # 可能来自一个聚类
    point_b = data[200]    # 可能来自另一个聚类

    # 编码两个点
    _, mean_a, log_var_a = encoder_forward(
        point_a, enc_w1, enc_b1, enc_w_mean, enc_b_mean, enc_w_logvar, enc_b_logvar
    )
    _, mean_b, log_var_b = encoder_forward(
        point_b, enc_w1, enc_b1, enc_w_mean, enc_b_mean, enc_w_logvar, enc_b_logvar
    )

    print(f"点 A：{[round(v, 3) for v in point_a]}")
    print(f"  → 潜空间均值：{[round(v, 3) for v in mean_a]}")
    print(f"点 B：{[round(v, 3) for v in point_b]}")
    print(f"  → 潜空间均值：{[round(v, 3) for v in mean_b]}\n")

    print("插值（从 A 到 B 共 5 步）：")
    for alpha in [0.0, 0.25, 0.5, 0.75, 1.0]:
        # 在潜空间中线性插值
        z_interp = [mean_a[i] * (1 - alpha) + mean_b[i] * alpha for i in range(LATENT_DIM)]

        # 解码插值后的潜空间点
        _, x_interp = decoder_forward(z_interp, dec_w1, dec_b1, dec_w2, dec_b2)

        print(f"  α={alpha:.2f}: z={[round(v, 3) for v in z_interp]} → x={[round(v, 3) for v in x_interp]}")

    print()

    print("=" * 60)
    print("推理：先验采样（生成）")
    print("=" * 60)
    print("从 z ~ N(0,1) 采样，解码生成新的数据点。\n")

    generated_points = []
    for _ in range(10):
        # 从先验 N(0,1) 采样
        z_sample = [random.gauss(0, 1) for _ in range(LATENT_DIM)]

        # 解码生成新的 2D 点
        _, x_gen = decoder_forward(z_sample, dec_w1, dec_b1, dec_w2, dec_b2)

        generated_points.append(x_gen)

    print("10 个生成的点：")
    for i, point in enumerate(generated_points):
        print(f"  {i + 1}. {[round(v, 3) for v in point]}")

    print()

    print("=" * 60)
    print("推理：重建质量")
    print("=" * 60)
    print("编码训练点，解码它们，比较原始与重建结果。\n")

    print("原始 → 重建（5 个样本）：")
    for i in range(5):
        x_orig = data[i * 100]  # 每隔 100 个点采样一个

        # 编码和解码
        _, mean, log_var = encoder_forward(
            x_orig, enc_w1, enc_b1, enc_w_mean, enc_b_mean, enc_w_logvar, enc_b_logvar
        )
        z = mean  # 使用均值（不采样）来检查重建质量
        _, x_rec = decoder_forward(z, dec_w1, dec_b1, dec_w2, dec_b2)

        # 计算重建误差
        error = math.sqrt(sum((x_orig[j] - x_rec[j]) ** 2 for j in range(len(x_orig))))

        print(f"  {[round(v, 3) for v in x_orig]} → {[round(v, 3) for v in x_rec]} (误差: {error:.4f})")

    print()
    print("VAE 训练和推理完成。")
