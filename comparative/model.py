import torch.nn as nn
from torchvision import models

class ResNet18(nn.Module):
    def __init__(self, num_classes=6):
        super(ResNet18, self).__init__()
        self.model = models.resnet18(pretrained=False)
        # 修改全连接层以匹配类别数
        num_ftrs = self.model.fc.in_features
        self.model.fc = nn.Linear(num_ftrs, num_classes)

    def forward(self, x):
        return self.model(x)




# import torch.nn as nn
# from torchvision import models
#
#
# class ResNet18(nn.Module):
#     def __init__(self, num_classes=6):
#         super(ResNet18, self).__init__()
#
#         # 1. 加载预训练的 ResNet18
#         # 使用 weights=... 代替 deprecated 的 pretrained=True
#         self.model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
#
#         # 2. 适配单通道输入 (关键修正)
#         original_conv1_weights = self.model.conv1.weight.data
#         # 对 3 个输入通道的权重取平均，得到新的 1 通道权重
#         new_conv1_weights = original_conv1_weights.mean(dim=1, keepdim=True)
#
#         # 替换原始的 3 通道 conv1 为新的 1 通道 conv1
#         self.model.conv1 = nn.Conv2d(
#             in_channels=1,
#             out_channels=64,
#             kernel_size=(7, 7),
#             stride=(2, 2),
#             padding=(3, 3),
#             bias=False
#         )
#
#         # 赋值平均后的权重
#         self.model.conv1.weight.data = new_conv1_weights
#
#         # 3. 修改最后的全连接层以匹配类别数
#         num_ftrs = self.model.fc.in_features
#         self.model.fc = nn.Linear(num_ftrs, num_classes)
#
#     def forward(self, x):
#         return self.model(x)