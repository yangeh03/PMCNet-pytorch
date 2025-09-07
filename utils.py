import os
import numpy as np
from PIL import Image
import cv2
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
from sklearn.metrics import precision_recall_curve, auc
import matplotlib.pyplot as plt

class Evaluator:
    def __init__(self):
        self.Dice = list()
        self.IoU_polyp = list()

    def evaluate(self, pred, gt):
        pred_binary = pred
        pred_binary_inverse = (pred_binary == 0)

        gt_binary = (gt >= 0.5)
        gt_binary_inverse = (gt_binary == 0)

        TP = (pred_binary * gt_binary).sum()
        FP = (pred_binary * gt_binary_inverse).sum()
        TN = (pred_binary_inverse * gt_binary_inverse).sum()
        FN = (pred_binary_inverse * gt_binary).sum()

        if TP == 0:
            TP = 0.1
        Recall = TP / (TP + FN)
        Precision = TP / (TP + FP)
        Dice = 2 * Precision * Recall / (Precision + Recall)
        Accuracy = (TP + TN) / (TP + FP + FN + TN)
        IoU_polyp = TP / (TP + FP + FN)

        return Dice, IoU_polyp

    def update(self, pred, gt):
        dice, ioU_polyp = self.evaluate(pred, gt)
        self.Dice.append(dice)
        self.IoU_polyp.append(ioU_polyp)

    def show(self):
        return round(np.mean(self.Dice) * 100, 2), round(np.mean(self.IoU_polyp) * 100, 2)


def resize_label(masks, w, h):
    new_mask = []
    for i in range(len(masks)):
        label = cv2.resize(masks[i], (w, h), interpolation=cv2.INTER_NEAREST)
        new_mask.append(label)
    return np.array(new_mask)


def make_label(label, num_classes=5):
    new = np.eye(num_classes)[label]
    return new


class CustomDataset(Dataset):
    def __init__(self, image_paths, mask_paths, transform=None):
        self.image_paths = image_paths
        self.mask_paths = mask_paths
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        image = Image.open(self.image_paths[idx]).convert('RGB')
        mask = Image.open(self.mask_paths[idx]).convert('L')

        if self.transform:
            image = self.transform(image)
            mask = self.transform(mask)

        return image, mask


def data_generator(batch_size, target_size, train_path, image_folder='image', mask_folder='label', seed=100):
    image_paths = sorted([os.path.join(train_path, image_folder, fname) for fname in os.listdir(os.path.join(train_path, image_folder))])
    mask_paths = sorted([os.path.join(train_path, mask_folder, fname) for fname in os.listdir(os.path.join(train_path, mask_folder))])

    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor()
    ])

    dataset = CustomDataset(image_paths, mask_paths, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    for img, mask in dataloader:
        labels = make_label(mask.numpy(), num_classes=5)
        yield img, labels


def get_full_test_data(imgs_dir, label_dir, h, w):
    image_names = sorted(os.listdir(imgs_dir))
    images_num = len(image_names)
    images = np.empty((images_num, h, w, 3))
    labels = np.empty((images_num, h, w))

    for iter_tot, name in enumerate(image_names):
        image = Image.open(os.path.join(imgs_dir, name))
        image = np.asarray(image)
        image = cv2.resize(image, (w, h), interpolation=cv2.INTER_NEAREST)
        label = Image.open(os.path.join(label_dir, name[:-4] + '.png'))
        label = np.asarray(label)
        label = cv2.resize(label, (w, h), interpolation=cv2.INTER_NEAREST)
        images[iter_tot] = image
        labels[iter_tot] = label

    return images, labels


def get_scores(pred, label):
    y_pred = pred.flatten()
    y_true = label.flatten()
    return y_pred, y_true


def PR_AUC(pred, label):
    y_pred, y_true = get_scores(pred, label)
    precision, recall, _ = precision_recall_curve(y_true, y_pred)
    pr_auc = auc(recall, precision)
    return pr_auc


def save_results(images, probs, labels, save_dir, h, w):
    predictions = np.argmax(probs, axis=-1)
    test_num = len(images)
    for i in range(test_num):
        gray_image = images[i]
        label = labels[i]
        pred = predictions[i]

        label_vis = np.zeros((h, w, 3), np.uint8)
        label_vis[label == 1] = [255, 0, 0]
        label_vis[label == 2] = [0, 255, 0]
        label_vis[label == 3] = [0, 0, 255]
        label_vis[label == 4] = [255, 0, 255]

        pred_vis = np.zeros((h, w, 3), np.uint8)
        pred_vis[pred == 1] = [255, 0, 0]
        pred_vis[pred == 2] = [0, 255, 0]
        pred_vis[pred == 3] = [0, 0, 255]
        pred_vis[pred == 4] = [255, 0, 255]
        cv2.imwrite(os.path.join(save_dir, 'Pred' + str(i) + '.png'), pred_vis[:, :, ::-1])


def multi_data_generator(batch_size, target_size, train_path, image_folder='images', mask_folder='masks', seed=1000):
    w, h = 1440, 960
    image_paths = sorted([os.path.join(train_path, image_folder, fname) for fname in os.listdir(os.path.join(train_path, image_folder))])
    mask_paths = sorted([os.path.join(train_path, mask_folder, fname) for fname in os.listdir(os.path.join(train_path, mask_folder))])

    transform = transforms.Compose([
        transforms.Resize(target_size),
        transforms.ToTensor()
    ])

    dataset = CustomDataset(image_paths, mask_paths, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=4)

    for img, mask in dataloader:
        labels = make_label(mask.numpy(), num_classes=5)
        label_2 = resize_label(mask.numpy(), w // 2, h // 2)
        label_4 = resize_label(mask.numpy(), w // 4, h // 4)
        label_8 = resize_label(mask.numpy(), w // 8, h // 8)
        label_16 = resize_label(mask.numpy(), w // 16, h // 16)
        label_2 = make_label(label_2, num_classes=5)
        label_4 = make_label(label_4, num_classes=5)
        label_8 = make_label(label_8, num_classes=5)
        label_16 = make_label(label_16, num_classes=5)
        yield img, [labels, label_2, label_4, label_8]
