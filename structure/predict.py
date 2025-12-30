import torch
from torchvision import transforms
from PIL import Image
from structure.model import MySteelDefectNet
import os


MODEL_PATH = 'weights/best_model.pth'
CLASSES = ['Cracked','Inclusion','Patches','Pitted Surface','Rolled-in Scale','Scratches']
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def predict_image(image_path):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.Grayscale(num_output_channels=1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5])
    ])

    # 加载图片
    try:
        image = Image.open(image_path).convert('L')
    except:
        print(f"无法打开图片: {image_path}")
        return

    image_tensor = transform(image).unsqueeze(0).to(DEVICE)

    # 加载模型
    model = MySteelDefectNet(num_classes=len(CLASSES)).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()

    with torch.no_grad():
        output = model(image_tensor)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        _, predicted_idx = torch.max(output, 1)

    predicted_class = CLASSES[predicted_idx.item()]
    confidence = probabilities[0][predicted_idx.item()].item()


    print(f"图片: {os.path.basename(image_path)}")
    print(f"预测类别: {predicted_class}")
    print(f"置信度: {confidence:.2%}")
