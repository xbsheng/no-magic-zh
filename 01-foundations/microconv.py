"""
滑动卷积核如何提取空间特征 —— 在 Transformer 之前驱动计算机视觉的
卷积（Convolutional）操作、池化和特征图。
"""
# 参考文献：卷积神经网络（CNN（卷积神经网络）） (LeCun et al., 1998) 应用于模式识别。
# 本实现使用标量自动微分从零构建了一个最小的 CNN，展示了
# 学习到的卷积核如何变成边缘检测器，以及池化如何提供平移不变性。
# 架构简化：单卷积层、8x8 图像、标量（非张量）自动微分。

from __future__ import annotations

import math
import random
import time

random.seed(42)


# === 常量与超参数 ===

# 图像和数据集
IMAGE_SIZE = 8            # 8x8 二值图像 —— 足够小以支持标量自动微分
NUM_CLASSES = 4           # 水平、垂直、对角、十字
TRAIN_SAMPLES = 200       # 每类的训练样本数
TEST_SAMPLES = 40         # 每类的测试样本数
NOISE_PROB = 0.05         # 翻转像素的概率（增加多样性）

# 卷积架构
KERNEL_SIZE = 3           # 3x3 卷积核 —— 边缘检测的标准尺寸
NUM_KERNELS = 4           # 每个卷积核一个特征图 —— 足以学习 4 种模式类型
PADDING = 0               # 无填充：输出缩小 (kernel_size - 1)
STRIDE = 1                # 每次滑动一个像素
CONV_OUT = IMAGE_SIZE - KERNEL_SIZE + 1  # 8 - 3 + 1 = 6（卷积后的输出空间维度）
POOL_SIZE = 2             # 2x2 最大池化
POOL_OUT = CONV_OUT // POOL_SIZE         # 6 // 2 = 3（池化后的输出空间维度）
FLAT_DIM = NUM_KERNELS * POOL_OUT * POOL_OUT  # 4 * 3 * 3 = 36（展平后的特征向量）

# 训练
LEARNING_RATE = 0.005
BETA1 = 0.9
BETA2 = 0.999
EPS_ADAM = 1e-8
NUM_EPOCHS = 12
BATCH_SIZE = 16           # 小批量梯度下降

# 提示：生产级 CNN 在 224x224 的图像上操作，每层 64 个以上的卷积核，
# 100 层以上。这个玩具规模（8x8、4 个卷积核、1 层）使标量自动微分可行，
# 但在真实图像尺寸下会慢得离谱 —— 张量库将整个卷积操作并行化。


# === 合成数据集 ===

# 生成具有四种不同模式类别的二值 8x8 图像。每个"图像"是一个浮点数
#（0.0 或 1.0）的列表的列表。选择这些模式是为了让学习到的 3x3 卷积核
# 收敛为可识别的边缘检测器 —— 水平卷积核、垂直卷积核等。

def make_horizontal(noise: float = NOISE_PROB) -> list[list[float]]:
    """生成一个有 2-3 条水平线的 8x8 图像。"""
    img = [[0.0] * IMAGE_SIZE for _ in range(IMAGE_SIZE)]
    num_lines = random.randint(2, 3)
    rows = random.sample(range(IMAGE_SIZE), num_lines)
    for r in rows:
        for c in range(IMAGE_SIZE):
            img[r][c] = 1.0
    # 添加噪声：随机翻转像素以使模式不那么简单
    for r in range(IMAGE_SIZE):
        for c in range(IMAGE_SIZE):
            if random.random() < noise:
                img[r][c] = 1.0 - img[r][c]
    return img


def make_vertical(noise: float = NOISE_PROB) -> list[list[float]]:
    """生成一个有 2-3 条垂直线的 8x8 图像。"""
    img = [[0.0] * IMAGE_SIZE for _ in range(IMAGE_SIZE)]
    num_lines = random.randint(2, 3)
    cols = random.sample(range(IMAGE_SIZE), num_lines)
    for c in cols:
        for r in range(IMAGE_SIZE):
            img[r][c] = 1.0
    for r in range(IMAGE_SIZE):
        for c in range(IMAGE_SIZE):
            if random.random() < noise:
                img[r][c] = 1.0 - img[r][c]
    return img


def make_diagonal(noise: float = NOISE_PROB) -> list[list[float]]:
    """生成一个有对角线（主对角线或反对角线）的 8x8 图像。"""
    img = [[0.0] * IMAGE_SIZE for _ in range(IMAGE_SIZE)]
    # 随机选择主对角线或反对角线，带轻微偏移以增加多样性
    offset = random.randint(-1, 1)
    use_anti = random.random() < 0.5
    for i in range(IMAGE_SIZE):
        if use_anti:
            j = IMAGE_SIZE - 1 - i + offset
        else:
            j = i + offset
        # 画 2 像素宽的对角线以增加可见性
        for dj in range(2):
            col = j + dj
            if 0 <= col < IMAGE_SIZE:
                img[i][col] = 1.0
    for r in range(IMAGE_SIZE):
        for c in range(IMAGE_SIZE):
            if random.random() < noise:
                img[r][c] = 1.0 - img[r][c]
    return img


def make_cross(noise: float = NOISE_PROB) -> list[list[float]]:
    """生成一个有十字形（一条水平线 + 一条垂直线）的 8x8 图像。"""
    img = [[0.0] * IMAGE_SIZE for _ in range(IMAGE_SIZE)]
    # 在随机位置放置十字
    center_r = random.randint(1, IMAGE_SIZE - 2)
    center_c = random.randint(1, IMAGE_SIZE - 2)
    for c in range(IMAGE_SIZE):
        img[center_r][c] = 1.0
    for r in range(IMAGE_SIZE):
        img[r][center_c] = 1.0
    for r in range(IMAGE_SIZE):
        for c in range(IMAGE_SIZE):
            if random.random() < noise:
                img[r][c] = 1.0 - img[r][c]
    return img


GENERATORS = [make_horizontal, make_vertical, make_diagonal, make_cross]
CLASS_NAMES = ["horizontal", "vertical", "diagonal", "cross"]


def generate_dataset(
    samples_per_class: int,
) -> tuple[list[list[list[float]]], list[int]]:
    """生成均衡的合成图像和标签数据集。"""
    images: list[list[list[float]]] = []
    labels: list[int] = []
    for class_id, gen_fn in enumerate(GENERATORS):
        for _ in range(samples_per_class):
            images.append(gen_fn())
            labels.append(class_id)
    # 打乱顺序但保持图像-标签配对
    combined = list(zip(images, labels))
    random.shuffle(combined)
    imgs, lbls = zip(*combined)
    return list(imgs), list(lbls)


# === 标量自动微分引擎 ===

class Value:
    """一个支持反向模式自动微分的标量值。

    通过 ._children 和 ._local_grads 跟踪计算历史，利用链式法则实现
    梯度计算。每个前向操作将其局部导数（dout/dinput）存储为闭包，
    然后 backward() 按反向拓扑顺序回放计算图，累积梯度。
    """
    __slots__ = ('data', 'grad', '_children', '_local_grads')

    def __init__(self, data: float, children: tuple = (), local_grads: tuple = ()):
        self.data = float(data)
        self.grad = 0.0
        self._children = children
        self._local_grads = local_grads

    def __add__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        # d(a+b)/da = 1, d(a+b)/db = 1
        return Value(self.data + other.data, (self, other), (1.0, 1.0))

    def __mul__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        # d(a*b)/da = b, d(a*b)/db = a
        return Value(self.data * other.data, (self, other), (other.data, self.data))

    def __pow__(self, exponent: float) -> Value:
        # d(x^n)/dx = n * x^(n-1)
        return Value(
            self.data ** exponent, (self,),
            (exponent * self.data ** (exponent - 1),)
        )

    def __neg__(self) -> Value:
        return self * -1.0

    def __radd__(self, other: float) -> Value:
        return self + other

    def __sub__(self, other: Value | float) -> Value:
        return self + (-other)

    def __rsub__(self, other: float) -> Value:
        return Value(other) + (-self)

    def __rmul__(self, other: float) -> Value:
        return self * other

    def __truediv__(self, other: Value | float) -> Value:
        other = other if isinstance(other, Value) else Value(other)
        return self * (other ** -1.0)

    def __rtruediv__(self, other: float) -> Value:
        return Value(other) * (self ** -1.0)

    def relu(self) -> Value:
        # d(relu(x))/dx = 1 if x > 0 else 0
        return Value(max(0.0, self.data), (self,), (float(self.data > 0),))

    def exp(self) -> Value:
        # d(e^x)/dx = e^x
        e = math.exp(self.data)
        return Value(e, (self,), (e,))

    def log(self) -> Value:
        # d(log(x))/dx = 1/x
        return Value(math.log(self.data), (self,), (1.0 / self.data,))

    def max_with(self, other: Value) -> Value:
        """两个 Value 的可微最大值 —— 梯度仅流向较大者。

        这是最大池化的核心操作。与 relu（与 0 取最大值）不同，
        这里比较两个被追踪的值，只将梯度路由到较大的那个。
        较小的值梯度为零，这意味着池化隐式地选择了
        哪个空间位置对下游分类最重要。
        """
        if self.data >= other.data:
            return Value(self.data, (self, other), (1.0, 0.0))
        return Value(other.data, (self, other), (0.0, 1.0))

    def backward(self) -> None:
        """通过反向模式自动微分计算梯度。

        构建计算图的拓扑排序，然后使用链式法则反向传播梯度：
        dL/dx = sum(dL/dy * dy/dx)，对每个依赖于 x 的输出 y 求和。
        """
        topo: list[Value] = []
        visited: set[int] = set()

        def build_topo(v: Value) -> None:
            vid = id(v)
            if vid not in visited:
                visited.add(vid)
                for child in v._children:
                    build_topo(child)
                topo.append(v)

        build_topo(self)
        self.grad = 1.0

        for v in reversed(topo):
            for child, local_grad in zip(v._children, v._local_grads):
                child.grad += local_grad * v.grad


# === 卷积操作 ===

# 卷积的核心洞察：与其将每个输入像素连接到每个输出神经元（全连接），
# 我们让一个小卷积核在图像上滑动。这强制了两个先验：
# (1) 局部性 —— 特征从邻近像素中检测，
# (2) 权重共享 —— 相同的检测器在每个空间位置运行。
# 这些先验极大地减少了参数数量，并编码了视觉特征可以出现在
# 图像任何位置的假设。

def conv2d(
    image: list[list[Value]],
    kernel: list[list[Value]],
    bias: Value,
) -> list[list[Value]]:
    """对图像应用单个 3x3 卷积核。

    数学公式：out[i,j] = sum_m sum_n kernel[m,n] * image[i+m, j+n] + bias
    其中 m,n 遍历卷积核维度（3x3 卷积核的 0..2）。

    卷积核以 stride=1、无填充在图像上滑动。输出空间维度在每个方向
    缩小 (kernel_size - 1)：8x8 图像配 3x3 卷积核产生 6x6 特征图。

    Args:
        image: [H, W] 的 Value 对象网格
        kernel: [K, K] 的学习 Value 权重网格
        bias: 标量 Value 偏置，加到每个输出位置

    Returns:
        [H-K+1, W-K+1] 的 Value 对象网格（"特征图"）
    """
    h = len(image)
    w = len(image[0])
    k = len(kernel)
    out_h = h - k + 1
    out_w = w - k + 1
    output: list[list[Value]] = []

    for i in range(out_h):
        row: list[Value] = []
        for j in range(out_w):
            # 卷积核与位置 (i, j) 处的图像块的点积
            # 这就是赋予 CNN 名称的"滑动窗口"操作。
            val = bias
            for m in range(k):
                for n in range(k):
                    val = val + kernel[m][n] * image[i + m][j + n]
            row.append(val)
        output.append(row)
    return output


def max_pool2d(feature_map: list[list[Value]], pool_size: int = 2) -> list[list[Value]]:
    """通过在每个 pool_size x pool_size 窗口中取最大值来下采样特征图。

    最大池化有两个目的：
    1. 降维 —— 将空间维度减半（少 4 倍的值）
    2. 平移不变性 —— 如果特征在池化窗口内移动了 1 个像素，
       输出不变。这使模型对小的空间位移具有鲁棒性。

    数学公式：out[i,j] = max(feature_map[2i:2i+2, 2j:2j+2])

    提示：生产级 CNN 通常使用 stride-2 卷积替代池化。
    最大池化在教学上更清晰，且具有历史奠基意义（LeNet、AlexNet）。
    """
    h = len(feature_map)
    w = len(feature_map[0])
    out_h = h // pool_size
    out_w = w // pool_size
    output: list[list[Value]] = []

    for i in range(out_h):
        row: list[Value] = []
        for j in range(out_w):
            # 在 pool_size x pool_size 窗口中找最大值
            # 使用 Value.max_with 保持操作可微
            current_max = feature_map[i * pool_size][j * pool_size]
            for m in range(pool_size):
                for n in range(pool_size):
                    if m == 0 and n == 0:
                        continue
                    current_max = current_max.max_with(
                        feature_map[i * pool_size + m][j * pool_size + n]
                    )
            row.append(current_max)
        output.append(row)
    return output


# === 模型定义 ===

# 架构：Input(8x8) → Conv(4 个卷积核, 3x3) → ReLU → MaxPool(2x2) → Flatten → Linear → Softmax
#
# 这是一个最小的 CNN 分类器。一个卷积层配 4 个卷积核提取空间特征
#（边缘、线条），ReLU 引入非线性，最大池化降低空间维度并
# 添加平移不变性，线性层将展平的特征映射到类别 logits。
#
# 提示：真实的 CNN（VGG、ResNet）堆叠许多卷积层，卷积核数量递增
#（64 → 128 → 256 → 512）。每层捕获越来越抽象的特征：
# 边缘 → 纹理 → 部件 → 物体。我们的单层只能捕获低级边缘模式，
# 但这对合成的线条检测任务已经足够。

def init_parameters() -> dict:
    """初始化所有模型参数：卷积核、偏置和线性层。

    返回命名参数的字典。卷积核使用小的高斯噪声初始化
    （Kaiming 风格：std = sqrt(2 / fan_in)，其中 fan_in = kernel_size^2 = 9）。
    """
    params: dict = {}

    # Kaiming 初始化：std = sqrt(2 / fan_in) 帮助 ReLU 网络在各层间
    # 保持激活值方差。fan_in = 9（3x3 卷积核）时，std ≈ 0.47。
    kernel_std = math.sqrt(2.0 / (KERNEL_SIZE * KERNEL_SIZE))

    # 卷积核：NUM_KERNELS 个独立的 3x3 滤波器
    # 每个卷积核学习检测不同的空间模式（水平边缘、垂直边缘、
    # 对角线等）
    for k in range(NUM_KERNELS):
        params[f'conv_kernel_{k}'] = [
            [Value(random.gauss(0, kernel_std)) for _ in range(KERNEL_SIZE)]
            for _ in range(KERNEL_SIZE)
        ]
        params[f'conv_bias_{k}'] = Value(0.0)

    # 线性分类器：将展平的特征向量映射到类别 logits
    # 输入：FLAT_DIM = NUM_KERNELS * POOL_OUT * POOL_OUT = 4 * 3 * 3 = 36
    # 输出：NUM_CLASSES = 4
    linear_std = math.sqrt(2.0 / FLAT_DIM)
    params['linear_w'] = [
        [Value(random.gauss(0, linear_std)) for _ in range(FLAT_DIM)]
        for _ in range(NUM_CLASSES)
    ]
    params['linear_b'] = [Value(0.0) for _ in range(NUM_CLASSES)]

    return params


def flatten(feature_maps: list[list[list[Value]]]) -> list[Value]:
    """将多个 2D 特征图展平为单个 1D 向量。

    将 [NUM_KERNELS, POOL_OUT, POOL_OUT] 转换为 [NUM_KERNELS * POOL_OUT * POOL_OUT]。
    这连接了空间卷积层和全连接分类器。
    """
    flat: list[Value] = []
    for fmap in feature_maps:
        for row in fmap:
            flat.extend(row)
    return flat


def softmax(logits: list[Value]) -> list[Value]:
    """数值稳定的 Softmax：将 logits 转换为概率。

    在 exp() 之前减去 max(logits) 以防止溢出。如果没有此技巧，
    logits > 700 会导致 exp() 返回 inf。

    数学公式：softmax(x_i) = exp(x_i - max(x)) / sum_j exp(x_j - max(x))
    """
    max_val = max(v.data for v in logits)
    exp_vals = [(v - max_val).exp() for v in logits]
    total = sum(exp_vals)
    return [e / total for e in exp_vals]


def safe_log(prob: Value) -> Value:
    """用于交叉熵损失中数值稳定的截断对数。

    通过截断到 1e-10 防止 log(0) = -inf。梯度 (1/x) 在截断值处求值，
    但 prob 仍然是子节点，因此梯度通过计算图反向流动。
    """
    clamped = max(prob.data, 1e-10)
    return Value(math.log(clamped), (prob,), (1.0 / clamped,))


def forward(image_data: list[list[float]], params: dict) -> list[Value]:
    """完整的 CNN 前向传播：Conv → ReLU → Pool → Flatten → Linear。

    Args:
        image_data: 原始 8x8 图像，浮点数（尚未包装为 Value）
        params: 模型参数字典

    Returns:
        logits: NUM_CLASSES 个 Value 的列表（未归一化的对数概率）
    """
    # 将原始图像像素包装为 Value 对象，使操作构建自动微分图
    image = [[Value(pixel) for pixel in row] for row in image_data]

    # 独立应用每个卷积核，产生 NUM_KERNELS 个特征图
    feature_maps: list[list[list[Value]]] = []
    for k in range(NUM_KERNELS):
        # Conv2d：卷积核在图像上滑动，产生 6x6 特征图
        fmap = conv2d(image, params[f'conv_kernel_{k}'], params[f'conv_bias_{k}'])

        # ReLU 激活：引入非线性。没有它，堆叠卷积层等价于
        # 单个线性变换（线性函数的复合仍是线性的）。
        # ReLU 让网络学习非线性决策边界。
        fmap = [[val.relu() for val in row] for row in fmap]

        # 最大池化：6x6 → 3x3（空间维度减小 2 倍）
        fmap = max_pool2d(fmap, POOL_SIZE)

        feature_maps.append(fmap)

    # 展平：[4, 3, 3] → [36]
    flat = flatten(feature_maps)

    # 线性分类器：logit_c = sum_j W[c,j] * flat[j] + bias[c]
    logits: list[Value] = []
    for c in range(NUM_CLASSES):
        val = params['linear_b'][c]
        for j in range(FLAT_DIM):
            val = val + params['linear_w'][c][j] * flat[j]
        logits.append(val)

    return logits


def compute_loss(logits: list[Value], target: int) -> Value:
    """单个样本的交叉熵损失。

    数学公式：L = -log(softmax(logits)[target])
    衡量模型对正确类别的"惊讶程度"。完美的模型给目标分配概率 1.0，
    损失为 -log(1) = 0。
    """
    probs = softmax(logits)
    return -safe_log(probs[target])


# === 训练循环 ===

if __name__ == "__main__":
    start_time = time.time()

    # 生成训练和测试数据集
    print("正在生成合成数据集...")
    train_images, train_labels = generate_dataset(TRAIN_SAMPLES)
    test_images, test_labels = generate_dataset(TEST_SAMPLES)
    print(f"  训练集：{len(train_images)} 张图像（每类 {TRAIN_SAMPLES} 张）")
    print(f"  测试集：{len(test_images)} 张图像（每类 {TEST_SAMPLES} 张）")

    # 初始化模型参数
    params = init_parameters()

    # 将所有可训练参数收集到扁平列表中供优化器使用
    param_list: list[Value] = []
    for key in params:
        val = params[key]
        if isinstance(val, Value):
            param_list.append(val)
        elif isinstance(val, list):
            for item in val:
                if isinstance(item, Value):
                    param_list.append(item)
                elif isinstance(item, list):
                    for v in item:
                        if isinstance(v, Value):
                            param_list.append(v)

    print(f"  参数数量：{len(param_list)}")
    print(f"  架构：Conv({NUM_KERNELS}x{KERNEL_SIZE}x{KERNEL_SIZE}) → ReLU → "
          f"MaxPool({POOL_SIZE}x{POOL_SIZE}) → Linear({FLAT_DIM}→{NUM_CLASSES})\n")

    # Adam 优化器状态（每个参数的动量和方差）
    m_state = [0.0] * len(param_list)
    v_state = [0.0] * len(param_list)
    adam_t = 0  # 全局步数计数器，用于偏差校正

    # 训练循环
    print("开始训练...")
    num_batches = len(train_images) // BATCH_SIZE

    for epoch in range(NUM_EPOCHS):
        # 每轮打乱训练数据
        combined = list(zip(train_images, train_labels))
        random.shuffle(combined)
        shuffled_images = [c[0] for c in combined]
        shuffled_labels = [c[1] for c in combined]

        epoch_loss = 0.0
        epoch_correct = 0

        for batch_start in range(0, len(shuffled_images) - BATCH_SIZE + 1, BATCH_SIZE):
            adam_t += 1
            batch_loss_val = 0.0

            # 在小批量上累积梯度后再更新权重。
            # 这平均了单个梯度中的噪声，稳定了训练。
            for i in range(BATCH_SIZE):
                idx = batch_start + i
                img = shuffled_images[idx]
                label = shuffled_labels[idx]

                logits = forward(img, params)
                loss = compute_loss(logits, label)
                loss.backward()

                batch_loss_val += loss.data

                # 跟踪准确率
                predicted = max(range(NUM_CLASSES), key=lambda c: logits[c].data)
                if predicted == label:
                    epoch_correct += 1

            epoch_loss += batch_loss_val

            # Adam 优化器更新
            lr_t = LEARNING_RATE * (1.0 - epoch / NUM_EPOCHS)  # 线性学习率衰减

            for i, p in enumerate(param_list):
                # 在批次上取平均梯度
                g = p.grad / BATCH_SIZE

                m_state[i] = BETA1 * m_state[i] + (1.0 - BETA1) * g
                v_state[i] = BETA2 * v_state[i] + (1.0 - BETA2) * g * g

                # 偏差校正：没有它，早期更新会偏向零
                m_hat = m_state[i] / (1.0 - BETA1 ** adam_t)
                v_hat = v_state[i] / (1.0 - BETA2 ** adam_t)

                p.data -= lr_t * m_hat / (math.sqrt(v_hat) + EPS_ADAM)
                p.grad = 0.0

        avg_loss = epoch_loss / len(shuffled_images)
        accuracy = epoch_correct / len(shuffled_images) * 100
        elapsed = time.time() - start_time
        print(f"  轮次 {epoch + 1:>2}/{NUM_EPOCHS} | 损失: {avg_loss:.4f} | "
              f"训练准确率: {accuracy:.1f}% | 用时: {elapsed:.1f}s")

    print(f"\n训练完成（{time.time() - start_time:.1f}s）\n")

    # === 卷积核可视化 ===

    # 将学习到的 3x3 卷积核显示为 ASCII 艺术图。训练后，卷积核应该看起来像
    # 边缘检测器：水平卷积核显示强水平梯度，垂直卷积核显示垂直梯度等。
    # 卷积核的权重决定了每个特征图对什么空间模式响应 —— 这就是"学习到的表示"。

    print("学习到的卷积核（ASCII 可视化）:")
    print("  越暗 = 越负，越亮 = 越正")
    print("  有效的卷积核看起来像边缘/线条检测器\n")

    # 将卷积核权重映射到 ASCII 亮度字符
    ascii_chars = " .:-=+*#%@"  # 暗到亮

    for k in range(NUM_KERNELS):
        kernel = params[f'conv_kernel_{k}']
        # 找到权重范围以便归一化
        weights = [kernel[m][n].data for m in range(KERNEL_SIZE) for n in range(KERNEL_SIZE)]
        w_min = min(weights)
        w_max = max(weights)
        w_range = w_max - w_min if w_max > w_min else 1.0

        print(f"  卷积核 {k}（偏置={params[f'conv_bias_{k}'].data:+.3f}）:")
        for m in range(KERNEL_SIZE):
            row_str = "    "
            for n in range(KERNEL_SIZE):
                # 将权重归一化到 [0, 1] 然后映射到 ASCII 字符
                normalized = (kernel[m][n].data - w_min) / w_range
                char_idx = min(int(normalized * (len(ascii_chars) - 1)), len(ascii_chars) - 1)
                # 每个单元格用 2 个字符以在终端中获得方形长宽比
                row_str += ascii_chars[char_idx] * 3 + " "
            # 在 ASCII 旁显示原始权重值
            raw = " ".join(f"{kernel[m][n].data:+.2f}" for n in range(KERNEL_SIZE))
            row_str += f"  [{raw}]"
            print(row_str)
        print()

    # === 推理与结果 ===

    print("正在测试集上评估...\n")

    correct = 0
    class_correct = [0] * NUM_CLASSES
    class_total = [0] * NUM_CLASSES
    confusion = [[0] * NUM_CLASSES for _ in range(NUM_CLASSES)]

    for img, label in zip(test_images, test_labels):
        logits = forward(img, params)
        predicted = max(range(NUM_CLASSES), key=lambda c: logits[c].data)
        if predicted == label:
            correct += 1
            class_correct[label] += 1
        class_total[label] += 1
        confusion[label][predicted] += 1

    total = len(test_images)
    print(f"测试准确率：{correct}/{total}（{correct / total * 100:.1f}%）\n")

    print("各类准确率:")
    for c in range(NUM_CLASSES):
        acc = class_correct[c] / class_total[c] * 100 if class_total[c] > 0 else 0
        print(f"  {CLASS_NAMES[c]:>12}: {class_correct[c]}/{class_total[c]}（{acc:.1f}%）")

    print("\n混淆矩阵（行=真实，列=预测）:")
    header = "             " + "".join(f"{CLASS_NAMES[c]:>12}" for c in range(NUM_CLASSES))
    print(header)
    for r in range(NUM_CLASSES):
        row_str = f"  {CLASS_NAMES[r]:>10}"
        for c in range(NUM_CLASSES):
            row_str += f"{confusion[r][c]:>12}"
        print(row_str)

    # 展示几个分类示例
    print("\n样本预测:")
    for i in range(min(8, len(test_images))):
        img = test_images[i]
        label = test_labels[i]
        logits = forward(img, params)
        probs = softmax(logits)
        predicted = max(range(NUM_CLASSES), key=lambda c: logits[c].data)
        prob_str = ", ".join(f"{CLASS_NAMES[c]}:{probs[c].data:.2f}" for c in range(NUM_CLASSES))
        status = "正确" if predicted == label else "错误"
        print(f"  [{status:>4}] 真实={CLASS_NAMES[label]:>10}, "
              f"预测={CLASS_NAMES[predicted]:>10} | {prob_str}")

    elapsed = time.time() - start_time
    print(f"\n总运行时间：{elapsed:.1f}s")
