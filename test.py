import os
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import precision_recall_curve, auc
from model import PMCNet

# 设置GPU
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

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

        return image, label, self.images[idx]

# 定义评估器
class Evaluator:
    def __init__(self):
        self.dice_scores = []
        self.iou_scores = []

    def update(self, pred, gt):
        intersection = np.sum((pred == 1) & (gt == 1))
        union = np.sum(pred == 1) + np.sum(gt == 1)
        dice = (2. * intersection) / union if union > 0 else 1
        iou = intersection / (union - intersection) if union > 0 else 1
        self.dice_scores.append(dice)
        self.iou_scores.append(iou)

    def show(self):
        return np.mean(self.dice_scores), np.mean(self.iou_scores)

# 加载数据
dataset = 'DDR'
if dataset == 'DDR':
    image_h, image_w = 1024, 1024
    image_dir = "data/DDRdataset/valid/image/"
    label_dir = "data/DDRdataset/valid/label/"
elif dataset == 'IDRID':
    image_h, image_w = 960, 1440
    image_dir = "./data/IDRID/test/images/"
    label_dir = "./data/IDRID/test/masks/"
elif dataset == 'epoch':
    image_h, image_w = 960, 1440
    image_dir = "./data/epoch/test/images/"
    label_dir = "./data/epoch/test/masks/"

save_dir = './result/'
model_name = 'weights/PMCNet_DDR59.pth'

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
test_dataset = CustomDataset(image_dir, label_dir, (image_h, image_w), transform=transform)
test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False)

# 加载模型
model = PMCNet(image_h, image_w, color_type=3, num_class=5).to(device)
model.load_state_dict(torch.load(model_name, map_location=device))
model.eval()

# 定义辅助函数
def PR_AUC(pred, label):
    precision, recall, thresholds = precision_recall_curve(label.ravel(), pred.ravel())
    print("AUC")
    return auc(recall, precision)

def save_results(images, probs, labels, filenames, save_dir, h, w):
    predictions = np.argmax(probs, axis=1)

    for i in range(len(images)):
        pred_vis = np.zeros((h, w, 3), np.uint8)
        label_vis = np.zeros((h, w, 3), np.uint8)

        for j, color in enumerate([[0, 0, 0], [255, 0, 0], [0, 255, 0], [0, 0, 255], [255, 0, 255]]):
            pred_vis[predictions[i] == j] = color
            label_vis[labels[i] == j] = color

        base_name = os.path.splitext(filenames[i])[0]
        cv2.imwrite(os.path.join(save_dir, f'Pred_{base_name}.png'), pred_vis)
        cv2.imwrite(os.path.join(save_dir, f'Label_{base_name}.png'), label_vis)

# 进行预测和评估
all_images = []
all_labels = []
all_probs = []
all_filenames = []

with torch.no_grad():
    for images, labels, filenames in test_loader:
        images = images.to(device)
        outputs = model(images)
        probs = nn.Softmax(dim=1)(outputs)
        all_images.append(images.cpu().numpy())
        all_labels.append(labels.cpu().numpy())
        all_probs.append(probs.cpu().numpy())
        all_filenames.extend(filenames)  # 保持原始文件名


print("all_images:"+ str(len(all_images)))
print("all_labels"+ str(len(all_labels)))
print("all_probs"+ str(len(all_probs)))

all_images = np.concatenate(all_images, axis=0)
all_labels = np.concatenate(all_labels, axis=0)
all_probs = np.concatenate(all_probs, axis=0)

print("all_images:"+ str(all_images.shape))
print("all_labels"+ str(all_labels.shape))
print("all_probs"+ str(all_probs.shape))

# 保存结果
save_results(all_images, all_probs, all_labels, all_filenames, save_dir, image_h, image_w)
print("ok")


EX = PR_AUC(all_probs[:, 1, :, :], (all_labels == 1).astype(np.uint8))
HE = PR_AUC(all_probs[:, 2, :, :], (all_labels == 2).astype(np.uint8))
MA = PR_AUC(all_probs[:, 3, :, :], (all_labels == 3).astype(np.uint8))
SE = PR_AUC(all_probs[:, 4, :, :], (all_labels == 4).astype(np.uint8))
print("EX: " + str(EX), "HE: " + str(HE), "MA: " + str(MA), "SE: " + str(SE), 'Mean: ' + str((EX + HE + MA + SE) / 4))

# 保存结果
save_results(all_images, all_probs, all_labels, all_filenames, save_dir, image_h, image_w)
print("ok")

# 定义评估器并评估
evaluator_EX = Evaluator()
evaluator_HE = Evaluator()
evaluator_MA = Evaluator()
evaluator_SE = Evaluator()

predictions = np.argmax(all_probs, axis=1)

num = len(predictions)
for i in range(num):
    evaluator_EX.update(predictions[i] == 1, all_labels[i] == 1)
    evaluator_HE.update(predictions[i] == 2, all_labels[i] == 2)
    evaluator_MA.update(predictions[i] == 3, all_labels[i] == 3)
    evaluator_SE.update(predictions[i] == 4, all_labels[i] == 4)

ex_dice, ex_iou = evaluator_EX.show()
he_dice, he_iou = evaluator_HE.show()
ma_dice, ma_iou = evaluator_MA.show()
se_dice, se_iou = evaluator_SE.show()
mean_dice = (ex_dice + he_dice + ma_dice + se_dice) / 4
mean_iou = (ex_iou + he_iou + ma_iou + se_iou) / 4
print('mean_dice:', mean_dice, 'mean_iou:', mean_iou)
