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

train_set = datasets.CIFAR10(root=r"C:\Users\adgho\OneDrive\Desktop\cifar-10-python", train = True , transform = transform , download= False)
train_loader = DataLoader(train_set, batch_size=64, shuffle=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = LoopAlexNet(num_classes=10).to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

train_losses = []
test_losses = []
test_accuracies = []


from torch.cuda.amp import autocast, GradScaler
scaler = GradScaler()

num_epochs = 30

for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    total_batches = len(train_loader)

    for images, labels in train_loader:
        images = images.to(device)   # <---- FIX
        labels = labels.to(device)   # <---- FIX

        optimizer.zero_grad()

        with autocast():
            outputs = model(images)
            loss = criterion(outputs, labels)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()


        running_loss += loss.item()


    scheduler.step()
    epoch_loss = running_loss / total_batches
    train_losses.append(epoch_loss)
    print(f"Epoch [{epoch+1}/{num_epochs}] - Loss: {epoch_loss:.4f}")
