import os
import torch
import numpy as np
from PIL import Image
from glob import glob
import albumentations as A
from itertools import chain
import warnings

from operator import index
import pandas as pd
from torch.utils.data import Dataset, DataLoader

warnings.filterwarnings("ignore")


class MedicalDataset(Dataset):
    """
    Chest X-ray dataset loader with optional lung masks and segmentations.
    """

    def __init__(self, mode, rootdir='./datasets/chest-x-ray/', transform=None, image_size=256, augment=None):
        self.mode = mode
        self.rootdir = rootdir
        self.image_size = image_size
        self.transform = transform
        self.augment = augment

        extensions = ['*.png', '*.jpg', '*.jpeg', '*.tiff']

        if mode == 'train':
            image_dir = os.path.join(rootdir, 'train/all')
            mask_dir = None
        elif mode == 'test':
            image_dir = rootdir  # rootdir is now the direct path to the image folder
            mask_dir = os.path.join(os.path.dirname(rootdir), 'lung_masks')
        #elif mode == 'test':
        #    image_dir = os.path.join(rootdir, 'test_anomaly/images')
        #    mask_dir = os.path.join(rootdir, 'test_anomaly/lung_masks')
        else:
            raise ValueError(f"Unsupported mode: {mode}")

        all_images = list(chain.from_iterable(glob(os.path.join(image_dir, ext)) for ext in extensions))
        self.image_paths = sorted(all_images)

        if len(self.image_paths) == 0:
            raise RuntimeError(f"No image files found in {image_dir}")

        if mask_dir:
            self.mask_paths = [os.path.join(mask_dir, os.path.basename(p)) for p in self.image_paths]
        else:
            self.mask_paths = [None] * len(self.image_paths)

        if self.mode == 'test':
            seg_dir = os.path.join(rootdir, 'segmentation')
            self.segmentation_paths = [os.path.join(seg_dir, os.path.basename(p)) for p in self.image_paths]
        else:
            self.segmentation_paths = [None] * len(self.image_paths)

        if self.augment and self.mode == 'train':
            self.aug = A.Compose([
                A.Affine(rotate=5, p=0.5),
                A.Affine(translate_px=int(self.image_size // 32), p=0.5),
                A.RandomBrightnessContrast(brightness_limit=0.1, contrast_limit=0.1, p=0.5),
            ])

    def transform_volume(self, x):
        x = torch.from_numpy(x).unsqueeze(0).float()  # [1, H, W]
        x = (x - 0.5) / 0.5  # Normalize to [-1, 1]
        return x

    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, index):
        img_path = self.image_paths[index]
    
        # Load and resize image in grayscale
        img = Image.open(img_path).convert('L')
        img = img.resize((self.image_size, self.image_size))
        img_np = np.array(img).astype(np.float32) / 255.0  # Normalize to [0, 1]
    
        # Load lung mask (if available)
        if (self.mask_paths is not None and
            len(self.mask_paths) > index and
            self.mask_paths[index] is not None and
            os.path.exists(self.mask_paths[index])):
    
            mask = Image.open(self.mask_paths[index]).convert('L')
            mask = mask.resize((self.image_size, self.image_size))
            mask_np = np.array(mask).astype(np.uint8)
            mask_np = (mask_np > 0).astype(np.float32)  # Binary mask
        else:
            mask_np = np.ones((self.image_size, self.image_size), dtype=np.float32)  # Default mask: all 1s
    
        # Apply mask to image
        img_np[mask_np == 0] = 0
    
        # Apply data augmentation (if defined and in training mode)
        if self.augment and self.mode == 'train':
            augmented = self.aug(image=img_np, mask=mask_np)
            img_np = augmented['image']
            mask_np = augmented['mask']
            img_np[mask_np == 0] = 0
    
        # Convert image and mask to tensors
        if self.transform:
            img = self.transform(img_np)
        else:
            img = torch.tensor(img_np).unsqueeze(0).float()  # Shape: [1, H, W]
    
        mask = torch.tensor(mask_np).unsqueeze(0).float()    # Shape: [1, H, W]
        
        if mask.shape[-2:] != img.shape[-2:]:
            mask = F.interpolate(mask.float(), size=img.shape[-2:], mode='nearest')

    
        # Load segmentation mask (if available)
        if (self.segmentation_paths is not None and
            len(self.segmentation_paths) > index and
            self.segmentation_paths[index] is not None and
            os.path.exists(self.segmentation_paths[index])):
    
            seg = Image.open(self.segmentation_paths[index]).convert('L')
            seg = seg.resize((self.image_size, self.image_size))
            seg_np = np.array(seg).astype(np.uint8)
            seg_np = (seg_np > 0).astype(np.int64)  # Binary segmentation mask
        else:
            seg_np = np.zeros((self.image_size, self.image_size), dtype=np.int64)
    
        segmentation = torch.tensor(seg_np)  # Shape: [H, W]
    
        return {
            'img': img,
            'mask': mask,
            'segmentation': segmentation
        }