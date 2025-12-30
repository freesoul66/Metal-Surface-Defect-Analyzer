import os
import shutil
import random


# 路径
base_dir = os.path.dirname(os.path.abspath(__file__))  # 基础路径
original_data_dir = os.path.join(base_dir, 'data', 'NEU-CLS')  # 原始数据路径
split_data_dir = os.path.join(base_dir, 'data', 'NEU-CLS_Split')  # 划分后的数据路径

# 定义三个子集的目录
train_dir = os.path.join(split_data_dir, 'train')
val_dir = os.path.join(split_data_dir, 'val')
test_dir = os.path.join(split_data_dir, 'test')


def split_dataset():
    train_r = 0.7
    val_r = 0.2

    os.makedirs(split_data_dir, exist_ok=True)

    # 获取所有类别
    classes = [cla for cla in os.listdir(original_data_dir) if os.path.isdir(os.path.join(original_data_dir, cla))]

    # 遍历每个类别进行划分
    for cls in classes:
        cls_path = os.path.join(original_data_dir, cls)
        images = [f for f in os.listdir(cls_path) if f.lower().endswith(('.bmp', '.jpg', '.png'))]

        # 打乱顺序
        random.seed(0)
        random.shuffle(images)

        # 划分数据
        total_images = len(images)
        # 训练集
        train_end_idx = int(total_images * train_r)
        train_imgs = images[:train_end_idx]
        # 验证集
        val_end_idx = train_end_idx + int(total_images * val_r)
        val_imgs = images[train_end_idx:val_end_idx]
        # 测试集
        test_imgs = images[val_end_idx:]

        # 创建目标文件夹
        os.makedirs(os.path.join(train_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(val_dir, cls), exist_ok=True)
        os.makedirs(os.path.join(test_dir, cls), exist_ok=True)

        # 复制文件
        print(f"正在处理 {cls}: 训练集 {len(train_imgs)} 张, 验证集 {len(val_imgs)} 张, 测试集 {len(test_imgs)} 张")

        for img in train_imgs:
            shutil.copy(os.path.join(cls_path, img), os.path.join(train_dir, cls, img))

        for img in val_imgs:
            shutil.copy(os.path.join(cls_path, img), os.path.join(val_dir, cls, img))

        for img in test_imgs:
            shutil.copy(os.path.join(cls_path, img), os.path.join(test_dir, cls, img))

    print(f"\n数据集划分完成，保存在: {split_data_dir}")


if __name__ == '__main__':
    split_dataset()