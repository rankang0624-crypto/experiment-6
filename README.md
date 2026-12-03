
# 计算机视觉实验六：基于 Inception-v3 的服装图像分类
冉康 202410315072 人工智能242
## 一、实验目的

1. 理解深度学习中卷积神经网络的基本原理，了解 Inception-v3 网络模型的结构及特点。
2. 掌握 PyTorch 深度学习框架的基本使用方法，熟悉数据集加载、图像预处理和模型构建过程。
3. 理解迁移学习的基本思想，掌握使用预训练模型进行图像分类任务的方法。
4. 掌握模型训练和测试的基本流程，理解损失函数、优化器和准确率等评价指标。
5. 通过 Fashion-MNIST 服装图像数据集分类实验，观察模型训练过程中损失值和分类准确率的变化。

## 二、实验环境

| 实验项目 | 实验配置 |
|---|---|
| 操作系统 | Windows |
| 编程语言 | Python |
| 开发环境 | PyCharm |
| 深度学习框架 | PyTorch |
| 图像处理库 | Torchvision |
| 数值计算库 | NumPy |
| 实验模型 | Inception-v3 |
| 实验数据集 | Fashion-MNIST |
| 训练轮数 | 10 |
| Batch Size | 16 |
| 训练样本数量 | 100 |
| 测试样本数量 | 100 |

## 三、实验步骤及对应代码

### 1. 导入实验所需的库

**实验步骤：**

（1）打开 PyCharm，新建 Python 文件，命名为 `inception.py`。

（2）导入 PyTorch、Torchvision 和 NumPy 等实验所需的库。

（3）设置批次大小，并根据计算机配置自动选择 GPU 或 CPU。

**对应代码：**

```python
import torch
import torch.nn as nn
import torch.optim as optim

from torchvision import datasets, transforms, models
from torch.utils.data import Subset
import numpy as np

# 设置批次大小
batch_size = 16

# 自动选择计算设备
device = torch.device(
    'cuda' if torch.cuda.is_available() else 'cpu'
)

print("当前使用设备：", device)
```

<img width="1200" height="77" alt="image" src="https://github.com/user-attachments/assets/95440207-0f82-4d74-ac19-6ddbb7e24ecc" />


### 2. 加载 Fashion-MNIST 数据集并进行预处理

**实验步骤：**

（1）使用 Torchvision 加载 Fashion-MNIST 服装图像数据集。

（2）使用 Resize 将原始 28×28 图像调整为 299×299。

（3）使用 Grayscale 将灰度图像转换为三通道图像。

（4）使用 ToTensor 将图像转换为 PyTorch 张量。

（5）分别加载训练集和测试集。

**对应代码：**

```python
# 定义图像预处理方式
transform = transforms.Compose([
    transforms.Resize(299),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor()
])

# 加载训练集
train_full = datasets.FashionMNIST(
    'data',
    train=True,
    download=True,
    transform=transform
)

# 加载测试集
test_full = datasets.FashionMNIST(
    'data',
    train=False,
    download=True,
    transform=transform
)

print("训练集数量：", len(train_full))
print("测试集数量：", len(test_full))
```

<img width="356" height="235" alt="image" src="https://github.com/user-attachments/assets/3180155a-b3db-46f5-9575-12e4b80c5f22" />


### 3. 随机抽取实验数据并创建数据加载器

**实验步骤：**

（1）设置随机数生成器，保证数据抽取过程具有可重复性。

（2）从训练集中随机抽取100张图像。

（3）从测试集中随机抽取100张图像。

（4）使用 Subset 创建训练子集和测试子集。

（5）使用 DataLoader 实现批量数据读取，其中 Batch Size 设置为16。

**对应代码：**

```python
# 设置抽取样本数量
n = 100

# 设置随机数生成器
rng = np.random.default_rng(42)

# 随机抽取训练集索引
train_idx = rng.choice(
    len(train_full),
    n,
    replace=False
)

# 随机抽取测试集索引
test_idx = rng.choice(
    len(test_full),
    n,
    replace=False
)

# 创建训练数据加载器
train_loader = torch.utils.data.DataLoader(
    Subset(train_full, train_idx),
    batch_size=batch_size,
    shuffle=True
)

# 创建测试数据加载器
test_loader = torch.utils.data.DataLoader(
    Subset(test_full, test_idx),
    batch_size=batch_size,
    shuffle=False
)

print("训练批次数量：", len(train_loader))
print("测试批次数量：", len(test_loader))
```

<img width="325" height="138" alt="image" src="https://github.com/user-attachments/assets/ec4a2a1a-a72c-4fff-99f6-150b2764ecee" />

### 4. 构建 Inception-v3 预训练模型

**实验步骤：**

（1）使用 Torchvision 加载 Inception-v3 预训练模型。

（2）获取模型最后一层全连接层的输入特征数量。

（3）将原有分类层替换为输出10个类别的新分类层。

（4）将模型移动到指定计算设备。

**对应代码：**

```python
# 加载 Inception-v3 预训练模型
model = models.inception_v3(
    weights=models.Inception_V3_Weights.DEFAULT
)

# 修改最后的全连接层
model.fc = nn.Linear(
    model.fc.in_features,
    10
)

# 将模型移动到指定设备
model = model.to(device)

print(model)
```

<img width="1111" height="395" alt="image" src="https://github.com/user-attachments/assets/2ce4a59d-d46d-4c8b-9c35-504e53124ffb" />


### 5. 设置优化器和损失函数

**实验步骤：**

（1）选择 Adam 优化器，用于更新神经网络参数。

（2）将学习率设置为0.0001。

（3）使用 CrossEntropyLoss 交叉熵损失函数，计算模型预测结果与真实标签之间的差异。

**对应代码：**

```python
# 设置 Adam 优化器
optimizer = optim.Adam(
    model.parameters(),
    lr=1e-4
)

# 设置交叉熵损失函数
criterion = nn.CrossEntropyLoss()

print("优化器：Adam")
print("学习率：0.0001")
print("损失函数：CrossEntropyLoss")
```

<img width="532" height="182" alt="image" src="https://github.com/user-attachments/assets/425b33fa-cc73-4313-8f44-a18f11d9f0b5" />


### 6. 模型训练与测试

**实验步骤：**

（1）设置模型训练轮数为10轮。

（2）调用 model.train() 将模型设置为训练模式。

（3）从训练数据加载器中读取图像和标签。

（4）执行前向传播，计算模型预测结果。

（5）使用交叉熵损失函数计算损失值。

（6）通过反向传播计算梯度，并使用 Adam 优化器更新模型参数。

（7）调用 model.eval() 将模型切换为测试模式。

（8）使用测试集进行预测，计算分类准确率和平均损失值。

（9）输出每一轮的训练结果。

**对应代码：**

```python
# 设置训练轮数
epochs = 10

# 保存准确率和损失
accs = []
losses = []

# 开始训练
for epoch in range(epochs):

    model.train()

    for x, y in train_loader:

        x = x.to(device)
        y = y.to(device)

        # 梯度清零
        optimizer.zero_grad()

        # 前向传播
        output = model(x)

        # 获取分类结果
        logits = output.logits

        # 计算损失
        loss = criterion(logits, y)

        # 反向传播
        loss.backward()

        # 更新参数
        optimizer.step()

    # 切换为测试模式
    model.eval()

    correct = 0
    total_loss = 0.0

    # 测试阶段不计算梯度
    with torch.no_grad():

        for x, y in test_loader:

            x = x.to(device)
            y = y.to(device)

            # 模型预测
            output = model(x)

            # 测试模式下获取预测结果
            if hasattr(output, 'logits'):
                logits = output.logits
            else:
                logits = output

            # 累计损失
            total_loss += criterion(
                logits, y
            ).item()

            # 统计预测正确数量
            correct += (
                logits.argmax(1) == y
            ).sum().item()

    # 计算准确率
    acc = correct / len(test_loader.dataset)

    # 计算平均损失
    avg_loss = total_loss / len(test_loader)

    accs.append(acc)
    losses.append(avg_loss)

    print(
        f'epoch {epoch}: '
        f'loss={avg_loss:.4f}, '
        f'acc={acc:.4f}'
    )
```

<img width="500" height="406" alt="image" src="https://github.com/user-attachments/assets/efad18c3-bca6-4790-88e9-a3d4b32bafa6" />


### 7. 输出最终实验结果

**实验步骤：**

（1）获取模型最后一轮的测试准确率。

（2）获取模型最后一轮的测试损失。

（3）计算训练过程中最高测试准确率。

（4）计算训练过程中最低测试损失。

（5）输出实验最终结果。

**对应代码：**

```python
# 输出最终实验结果
print("\n========== 实验最终结果 ==========")

print("最终测试准确率：", accs[-1])

print("最终测试损失：", losses[-1])

print("最高测试准确率：", max(accs))

print("最低测试损失：", min(losses))

print("\n实验运行完成！")
```

<img width="496" height="200" alt="image" src="https://github.com/user-attachments/assets/3c0286a4-79e5-4586-a71a-334e71e00554" />


## 四、实验结果分析

本次实验使用 Fashion-MNIST 数据集进行服装图像分类，通过 Inception-v3 预训练模型完成迁移学习任务。

实验过程中，模型经过10轮训练，每轮训练完成后使用测试集计算分类准确率和平均损失值。

通过观察控制台输出的实验结果，可以分析以下内容：

1. **损失值分析：** 观察每轮测试损失的变化情况。如果损失值逐渐下降，说明模型预测结果与真实标签之间的差异有所减小。
2. **准确率分析：** 观察每轮测试准确率的变化情况。如果准确率逐渐提高，说明模型对服装图像的分类能力有所改善。
3. **模型性能分析：** 根据最终测试准确率和损失值，评价模型在本次实验数据上的分类效果。
4. **实验局限性：** 本次实验只随机抽取100张训练图片和100张测试图片，样本数量较少，实验结果可能存在较大波动，不能完全代表模型在完整数据集上的分类性能。

## 五、实验小结

通过本次计算机视觉实验，我利用 PyTorch 深度学习框架完成了基于 Inception-v3 预训练模型的 Fashion-MNIST 服装图像分类任务。实验首先对数据集进行加载和预处理，将原始灰度图像转换为三通道图像，并调整为299×299的输入尺寸，使其符合 Inception-v3 模型的输入要求。随后随机抽取训练集和测试集中的部分图像，构建数据加载器，并通过修改模型最后的全连接层，使其能够完成10种服装类别的分类任务。在模型训练过程中，使用 Adam 优化器和交叉熵损失函数，通过前向传播、反向传播和参数更新完成模型训练，最后利用测试集计算分类准确率和损失值。通过本次实验，我进一步掌握了 PyTorch 的基本使用方法，加深了对卷积神经网络和迁移学习原理的理解，熟悉了深度学习模型从数据预处理、网络构建到训练和测试的完整流程。同时也认识到训练数据量、模型参数和计算设备等因素会对实验结果产生影响，为今后进一步开展图像分类和深度学习实验积累了经验。
