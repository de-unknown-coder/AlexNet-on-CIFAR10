import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import sys, os
sys.path.append(os.path.abspath(".."))  # go up 1 folder to project root
from models.alexNet import LoopAlexNet

transform = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465),
                         (0.247, 0.243, 0.261))
])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LoopAlexNet(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

test_set = datasets.CIFAR10(root=r"C:\Users\adgho\OneDrive\Desktop\cifar-10-python", train = False , transform = transform , download= True)
test_loader  = DataLoader(test_set, batch_size=128, shuffle=False)


def evaluate(model, data_loader, criterion, device):
    model.eval()
    total = 0
    correct = 0
    eval_loss = 0

    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            eval_loss += loss.item()

            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

    accuracy = correct / total
    avg_loss = eval_loss / len(data_loader)
    return avg_loss, accuracy

test_losses=[]
test_accuracies=[]
test_loss, test_acc = evaluate(model, test_loader, criterion, device)
test_losses.append(test_loss)
test_accuracies.append(test_acc)

print(f"Test Loss: {test_loss:.4f}"
      f"Test Acc: {test_acc:.4f}")
