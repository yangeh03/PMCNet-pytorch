import os
import math
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torch.optim.lr_scheduler import LambdaLR
from model import PMCNet
from PIL import Image
import matplotlib.pyplot as plt

# 设置GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# 计算多类别交叉熵损失
def multi_class(y_true, y_pred):
    return nn.CrossEntropyLoss()(y_pred, y_true)

# 逐步衰减学习率的函数
def step_decay(epoch):
    initial_lrate = 0.0001
    epochs_drop = 60
    lrate = initial_lrate * math.pow(1 - (1 + epoch) / epochs_drop, 0.9)
    return lrate

# 定义数据集类
class CustomDataset(Dataset):
    def __init__(self, image_dir, label_dir, target_size, transform=None):
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.target_size = target_size
        self.transform = transform
        self.images = sorted(os.listdir(image_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image_path = os.path.join(self.image_dir, self.images[idx])
        image = cv2.imread(image_path)
        image = cv2.resize(image, self.target_size)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        label = np.zeros(self.target_size, dtype=np.uint8)
        for i, category in enumerate(['EX', 'HE', 'MA', 'SE'], start=1):
            # 将标签文件的扩展名从.jpg改为.tif
            label_filename = os.path.splitext(self.images[idx])[0] + '.tif'
            label_path = os.path.join(self.label_dir, category, label_filename)
            label_path = os.path.normpath(label_path)
            if os.path.exists(label_path):
                category_label = Image.open(label_path).convert('L')
                category_label = category_label.resize(self.target_size, Image.NEAREST)
                category_label = np.array(category_label)
                label[category_label > 0] = i

        if self.transform:
            image = Image.fromarray(image)
            image = self.transform(image)
        label = torch.tensor(label, dtype=torch.long)

        return image, label

# 设置数据集路径和图像尺寸
dataset = 'DDR'
if dataset == 'DDR':
    image_h, image_w = 1024, 1024
    train_path = "data/DDRdataset/lesion_segmentation/train"
    valid_path = "data/DDRdataset/lesion_segmentation/valid"
elif dataset == 'IDRID':
    image_h, image_w = 960, 1440
    train_path = "./data/IDRID/train_aug"
    valid_path = "./data/IDRID/valid"
elif dataset == 'epoch':
    image_h, image_w = 960, 1440
    train_path = "./data/epoch/train"
    valid_path = "./data/epoch/valid"

# 定义数据增强和预处理
transform = transforms.Compose([
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.RandomRotation(15),
    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.2),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# 创建数据集和数据加载器
batch_size = 1
train_image_dir = train_path + "/image/"
train_label_dir = train_path + "/label/"
valid_image_dir = valid_path + "/image/"
valid_label_dir = valid_path + "/label/"
train_dataset = CustomDataset(train_image_dir, train_label_dir, (image_h, image_w), transform=transform)
valid_dataset = CustomDataset(valid_image_dir, valid_label_dir,  (image_h, image_w), transform=transform)

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False)

# 定义模型
model = PMCNet(image_h, image_w, color_type=3, num_class=5).to(device)

# 定义优化器
optimizer = optim.Adam(model.parameters(), lr=0.0005)

# 定义学习率调度器
scheduler = LambdaLR(optimizer, lr_lambda=step_decay)

def train_one_epoch(model, train_loader, optimizer, device,epoch):
    model.train()
    total_loss = 0
    correct = 0
    i=0
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = multi_class(labels, outputs)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, predicted = torch.max(outputs, 1)
        correct += (predicted == labels).sum().item()
        print("epoch"+str(epoch)+"-----"+str(i))
        i = i+1
    accuracy = correct / len(train_loader.dataset)
    return total_loss / len(train_loader), accuracy

def validate(model, valid_loader, device):
    model.eval()
    total_loss = 0
    correct = 0
    with torch.no_grad():
        for images, labels in valid_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = multi_class(labels, outputs)
            total_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()

    accuracy = correct/ len(valid_loader.dataset)
    return total_loss / len(valid_loader), accuracy

# 可视化函数
def plot_and_save(epoch, train_losses, val_losses, train_accuracies, val_accuracies):
    epochs = range(1, epoch + 1)

    plt.figure(figsize=(12, 8))

    # 训练和验证损失
    plt.subplot(2, 1, 1)
    plt.plot(epochs, train_losses, 'bo-', label='Train Loss')
    plt.plot(epochs, val_losses, 'ro-', label='Val Loss')
    plt.title('Training and Validation Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.legend()

    # 训练和验证准确率
    plt.subplot(2, 1, 2)
    plt.plot(epochs, train_accuracies, 'bo-', label='Train Accuracy')
    plt.plot(epochs, val_accuracies, 'ro-', label='Val Accuracy')
    plt.title('Training and Validation Accuracy')
    plt.xlabel('Epochs')
    plt.ylabel('Accuracy')
    plt.legend()

    plt.tight_layout()
    plt.savefig(f'training_results.png')
    plt.close()

# 训练模型
num_epochs = 60
best_val_acc = 0
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []

for epoch in range(num_epochs):
    train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device, epoch)
    val_loss, val_acc = validate(model, valid_loader, device)
    scheduler.step(epoch)

    # 保存每个轮次的结果
    train_losses.append(train_loss)
    train_accuracies.append(train_acc)
    val_losses.append(val_loss)
    val_accuracies.append(val_acc)

    print(f"Epoch {epoch + 1}/{num_epochs}")
    print(f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}")
    print(f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

    # 保存最好的模型
    if val_acc > best_val_acc:
        best_val_acc = val_acc
        torch.save(model.state_dict(), f'./weights/PMCNet_DDR{epoch + 1:02d}.pth')

    # 在每个epoch结束时可视化结果并保存图像
    plot_and_save(epoch + 1, train_losses, val_losses, train_accuracies, val_accuracies)
