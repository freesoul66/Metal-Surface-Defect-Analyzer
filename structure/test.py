import torch
from sklearn.metrics import confusion_matrix, classification_report
import numpy as np
import os
from structure.dataset import get_data_loaders
from structure.model import MySteelDefectNet
from params import Params

# 配置参数
DATA_DIR = Params.data_dir
BATCH_SIZE = Params.batch_size
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 模型配置
WEIGHT_PATH = "weights/best_model.pth"
NUM_CLASSES = 6


def test():
    print("开始测试")

    # 准备数据
    try:
        _, _, test_loader, classes = get_data_loaders(DATA_DIR, BATCH_SIZE)
        print(f"成功加载 {len(test_loader.dataset)} 张测试图片。")
    except Exception as e:
        print(f"数据加载失败")
        return

    # 初始化模型并加载权重
    model = MySteelDefectNet(num_classes=NUM_CLASSES).to(DEVICE)

    if not os.path.exists(WEIGHT_PATH):
        print("权重文件未找到")
        return
    try:
        model.load_state_dict(torch.load(WEIGHT_PATH, map_location=DEVICE))
        print("成功加载模型权重")
    except RuntimeError as e:
        print("权重加载失败")
        return

    model.eval()  # 设置为评估模式

    # 推理
    all_preds = []
    all_labels = []

    print("\n正在推理")

    with torch.no_grad():
        for imgs, labels in test_loader:
            imgs = imgs.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs = model(imgs)
            preds = torch.argmax(outputs, dim=1)

            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    # 指标统计
    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)

    acc = (all_preds == all_labels).mean()
    cm = confusion_matrix(all_labels, all_preds)

    print("\n测试结果:")
    print(f"准确率 (Accuracy): {acc:.4f}")

    print("\n混淆矩阵 (Confusion Matrix):")

    print(cm)
    print(f"\n类别顺序: {classes}")

    print("\n分类报告 (Classification Report):")
    print(classification_report(
        all_labels,
        all_preds,
        target_names=classes,
    ))
