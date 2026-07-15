'''COCO and VOC Dataset Loaders for Object Detection'''
import os
import cv2
import torch
import numpy as np
from pathlib import Path
from torch.utils.data import Dataset, DataLoader
from . import __init__ as _


class COCODataset(Dataset):
    '''COCO format dataset loader with augmentation support.'''

    def __init__(self, root, split='train', img_size=640, augment=True,
                 cache_images=False, rect=False, stride=32, pad=0.0):
        self.root = Path(root)
        self.split = split
        self.img_size = img_size
        self.augment = augment
        self.stride = stride
        self.cache_images = cache_images

        self.img_dir = self.root / 'images' / split
        self.lbl_dir = self.root / 'labels' / split

        self.img_files = sorted(list(self.img_dir.glob('*.jpg')) +
                                list(self.img_dir.glob('*.png')) +
                                list(self.img_dir.glob('*.jpeg')))
        self.label_files = [self.lbl_dir / f'{p.stem}.txt' for p in self.img_files]

        self.labels = []
        for lf in self.label_files:
            if lf.exists():
                labels = []
                with open(lf) as f:
                    for line in f:
                        parts = list(map(float, line.strip().split()))
                        if len(parts) >= 5:
                            labels.append(parts)
                self.labels.append(labels)
            else:
                self.labels.append([])

        self.imgs = [None] * len(self.img_files)
        if cache_images:
            self._cache_images()

        if rect:
            self._rectangular_training()

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img = self._load_image(idx)
        labels = self.labels[idx].copy()
        orig_h, orig_w = img.shape[:2]

        # Transforms
        if self.augment:
            from ..utils.augment import HSVJitter
            img, labels = HSVJitter()(img, labels)

        img = cv2.resize(img, (self.img_size, self.img_size))
        img = img.transpose(2, 0, 1)  # HWC -> CHW
        img = torch.from_numpy(img).float() / 255.0

        if not labels:
            return img, torch.zeros((0, 5)), str(self.img_files[idx])

        labels_out = torch.zeros((len(labels), 5))
        for i, label in enumerate(labels):
            labels_out[i] = torch.tensor(label)
        return img, labels_out, str(self.img_files[idx])

    def _load_image(self, idx):
        if self.imgs[idx] is not None:
            return self.imgs[idx]
        img = cv2.imread(str(self.img_files[idx]))
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        return img

    def _cache_images(self):
        print(f'Caching {len(self.img_files)} COCO images...')
        for i in range(len(self.img_files)):
            self.imgs[i] = self._load_image(i)

    def _rectangular_training(self):
        pass

    @staticmethod
    def collate_fn(batch):
        imgs, labels, paths = zip(*batch)
        for i, lb in enumerate(labels):
            lb[:, 0] = i  # add batch index
        return torch.stack(imgs), torch.cat(labels, 0), paths


class VOCDataset(Dataset):
    '''PASCAL VOC format dataset loader.'''

    CLASSES = [
        'aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 'bus', 'car',
        'cat', 'chair', 'cow', 'diningtable', 'dog', 'horse',
        'motorbike', 'person', 'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor',
    ]

    def __init__(self, root, year='2012', split='train', img_size=416, augment=True):
        self.root = Path(root)
        self.year = year
        self.split = split
        self.img_size = img_size
        self.augment = augment
        self.class_to_idx = {c: i for i, c in enumerate(self.CLASSES)}
        self.img_files = []
        self.annotations = []
        self._load_split()

    def _load_split(self):
        split_file = self.root / 'ImageSets' / 'Main' / f'{self.split}.txt'
        if not split_file.exists():
            split_file = self.root / f'{self.split}.txt'
        if split_file.exists():
            with open(split_file) as f:
                ids = [line.strip() for line in f]
            self.img_files = [self.root / 'JPEGImages' / f'{i}.jpg' for i in ids]

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img = cv2.imread(str(self.img_files[idx]))
        if img is None:
            img = np.zeros((self.img_size, self.img_size, 3), dtype=np.uint8)
        h, w = img.shape[:2]
        img = cv2.resize(img, (self.img_size, self.img_size))
        img = img.transpose(2, 0, 1)
        img = torch.from_numpy(img).float() / 255.0
        # Placeholder: real VOC parsing needs XML parsing
        labels = torch.zeros((0, 5))
        return img, labels, str(self.img_files[idx])


def create_dataloader(dataset, batch_size=16, shuffle=True,
                      num_workers=4, pin_memory=True, collate_fn=None):
    '''Factory: create DataLoader with sensible defaults.'''
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        collate_fn=collate_fn or dataset.collate_fn
        if hasattr(dataset, 'collate_fn') else None,
        drop_last=False,
    )
