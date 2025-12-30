import torch
import torch.nn as nn
import torch.optim as optim
import os
from comparative.dataset import get_data_loaders
from comparative.model import ResNet18
import matplotlib.pyplot as plt
from params import Params


# 配置参数
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, Params.data_dir)
BATCH_SIZE = Params.batch_size
LR = Params.lr
EPOCHS = Params.epochs
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 保存路径
SAVE_DIR = "weights_resnet18"
os.makedirs(SAVE_DIR, exist_ok=True)


def train():
    # 准备数据
    train_loader, val_loader, classes = get_data_loaders(DATA_DIR, BATCH_SIZE)

    # 初始化模型
    model = ResNet18(num_classes=len(classes)).to(DEVICE)

    # 定义损失函数和优化器
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=LR)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    # 记录训练过程
    history = {'train_acc': [], 'val_acc': [], 'train_loss': [], 'val_loss': []}
    best_acc = 0.0

    # 训练循环
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for inputs, labels in train_loader:
            inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)

            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_acc = 100 * correct / total
        train_loss = running_loss / len(train_loader)

        scheduler.step()

        # 验证循环
        model.eval()
        val_correct = 0
        val_total = 0
        val_loss = 0.0
        with torch.no_grad():
            for inputs, labels in val_loader:
                inputs, labels = inputs.to(DEVICE), labels.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item()
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_acc = 100 * val_correct / val_total
        val_loss = val_loss / len(val_loader)

        print(f"Epoch [{epoch + 1}/{EPOCHS}]   "
              f"Train Loss: {train_loss:.4f}   Acc: {train_acc:.2f}%   |   "
              f"Val Loss: {val_loss:.4f}   Acc: {val_acc:.2f}%")

        # 记录数据
        history['train_acc'].append(train_acc)
        history['val_acc'].append(val_acc)
        history['train_loss'].append(train_loss)
        history['val_loss'].append(val_loss)

        # 保存最佳模型
        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), os.path.join(SAVE_DIR, "best_model.pth"))

    # 保存最后一轮模型
    torch.save(model.state_dict(), os.path.join(SAVE_DIR, "last_model.pth"))

    # 绘制曲线
    plt.figure(figsize=(10, 5))
    plt.subplot(1, 2, 1)
    plt.plot(history['train_acc'], label='Train Acc')
    plt.plot(history['val_acc'], label='Val Acc')
    plt.title('Accuracy')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(history['train_loss'], label='Train Loss')
    plt.plot(history['val_loss'], label='Val Loss')
    plt.title('Loss')
    plt.legend()

    plt.savefig('result_resnet18.png')
    plt.show()
