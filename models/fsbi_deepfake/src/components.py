import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from torchvision.models import efficientnet_b4, EfficientNet_B4_Weights
import pywt
import cv2
import numpy as np
from PIL import Image
import os
import random
from torch.utils.data import Dataset # Include Dataset for completeness if needed elsewhere

# 1. SELF-BLENDED IMAGES
def create_sbi(image_tensor, blend_ratio=0.75):
    h, w = image_tensor.shape[-2:]
    shift_x = random.randint(-15, 15)
    shift_y = random.randint(-15, 15)
    shifted = torch.roll(image_tensor, shifts=(shift_y, shift_x), dims=(-2, -1))
    sbi = (1 - blend_ratio) * image_tensor + blend_ratio * shifted
    return torch.clamp(sbi, 0, 1)

# 2. FIXED DWT FEATURES (Handles ALL tensor shapes!)
def dwt_features(image_tensor):
    # FIX: Handle any extra dimensions automatically
    while len(image_tensor.shape) > 4:
        image_tensor = image_tensor.squeeze(0)

    # Ensure 4D: [B, C, H, W] → take first image if batched
    if len(image_tensor.shape) == 4:
        image_tensor = image_tensor[0:1]  # Keep batch dim

    img_np = image_tensor.squeeze(0).permute(1, 2, 0).cpu().numpy()
    coeffs_list = []

    for channel in range(3):
        chan_img = img_np[:, :, channel]
        coeffs = pywt.dwt2(chan_img, 'haar', mode='reflect')
        cA = coeffs[0]
        cA = cv2.resize(cA, (img_np.shape[1], img_np.shape[0]))
        coeffs_list.append(cA)

    dwt_img = np.stack(coeffs_list, axis=-1)
    return torch.FloatTensor(dwt_img).permute(2, 0, 1).unsqueeze(0)

# 3. FIXED FSBI PIPELINE
def fsbi_pipeline(image_tensor):
    sbi = create_sbi(image_tensor)
    fsbi_features = dwt_features(sbi)
    return T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])(fsbi_features)

# 4. FSBI MODEL
class FSBI_Detector(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = efficientnet_b4(weights=EfficientNet_B4_Weights.IMAGENET1K_V1) # Use explicit weights enum
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 1)
        )
    def forward(self, x):
        # Model outputs raw logits, BCEWithLogitsLoss is used for training
        return self.backbone(x)

# Transform for inference (corresponds to test_transform)
inference_transform = T.Compose([
    T.Resize((380, 380)),
    T.ToTensor()
])

# QuickDataset Class (for completeness, if inference might involve loading data)
class QuickDataset(Dataset):
    def __init__(self, data_dir, split, transform=None):
        self.transform = transform
        self.samples = []
        base_split_dir = os.path.join(data_dir, split)

        if not os.path.exists(base_split_dir):
            raise FileNotFoundError(f"Split directory '{base_split_dir}' not found.")

        for label, folder_name in enumerate(['real', 'fake']):
            folder_path = os.path.join(base_split_dir, folder_name)
            if not os.path.exists(folder_path):
                # print(f"Warning: Folder '{folder_path}' not found. Skipping {folder_name} images for split {split}.") # Suppress during writefile
                continue

            imgs = [f for f in os.listdir(folder_path) if f.endswith(('.png', '.jpg', '.jpeg'))]
            self.samples.extend([(os.path.join(folder_path, img), label) for img in imgs])

        if not self.samples:
            raise ValueError(f"No samples found for split '{split}' in '{data_dir}'. Check paths and content.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = Image.open(img_path).convert('RGB')
        if self.transform:
            image = self.transform(image)
            image = fsbi_pipeline(image)
        return image, label
