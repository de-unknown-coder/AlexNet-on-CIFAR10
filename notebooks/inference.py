import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import sys, os
sys.path.append(os.path.abspath(".."))  # go up 1 folder to project root
from models.alexNet import LoopAlexNet
from PIL import Image
import torch
from models.alexNet import LoopAlexNet   # adjust import if needed

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LoopAlexNet(num_classes=10).to(device)


state_dict = torch.load("../savedModel/alexNet_CIFAR10.pth", map_location="cpu")
model.load_state_dict(state_dict)

model.eval()

transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.247, 0.243, 0.261))
])



def predict_image(img_path, model, transform, classes):
    # load image
    img = Image.open(img_path).convert("RGB")

    # apply your transform (must match training transform)
    x = transform(img)          # shape: (C, H, W)
    x = x.unsqueeze(0)          # shape: (1, C, H, W)

    # inference mode (no gradients)
    model.eval()
    with torch.no_grad():
        outputs = model(x)
        _, predicted = torch.max(outputs, 1)

    return classes[predicted.item()]

classes = ['airplane','automobile','bird','cat','deer',
           'dog','frog','horse','ship','truck']
image_path=("your_custom_image")
pred = predict_image("image_path", model, transform, classes)
print("Prediction:", pred)
