'''Data Augmentation Pipeline: Mosaic, MixUp, Cutout, HSV jitter'''
import random
import cv2
import numpy as np
import torch


class AlbumentationsWrapper:
    '''Wrapper for albumentations transforms with bbox support.'''
    def __init__(self, size=640, augment=True):
        try:
            import albumentations as A
            if augment:
                self.transform = A.Compose([
                    A.RandomResizedCrop(size, size, scale=(0.5, 1.0), ratio=(0.8, 1.2), p=0.5),
                    A.HorizontalFlip(p=0.5),
                    A.VerticalFlip(p=0.1),
                    A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
                    A.HueSaturationValue(hue_shift_limit=15, sat_shift_limit=30, val_shift_limit=20, p=0.5),
                    A.Blur(blur_limit=3, p=0.1),
                    A.CLAHE(clip_limit=2.0, p=0.1),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ], bbox_params=A.BboxParams(format='yolo', label_fields=['class_labels']))
            else:
                self.transform = A.Compose([
                    A.Resize(size, size),
                    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                ])
            self.use_albumentations = True
        except ImportError:
            self.use_albumentations = False
            self.size = size
            self.augment = augment

    def __call__(self, image, bboxes=None, class_labels=None):
        if self.use_albumentations:
            if bboxes is not None:
                result = self.transform(image=image, bboxes=bboxes, class_labels=class_labels or [])
                return result['image'], result['bboxes'], result['class_labels']
            result = self.transform(image=image)
            return result['image'], None, None
        else:
            return self._basic_transform(image, bboxes, class_labels)

    def _basic_transform(self, image, bboxes, class_labels):
        image = cv2.resize(image, (self.size, self.size))
        image = image.astype(np.float32) / 255.0
        return image.transpose(2, 0, 1), bboxes, class_labels


class MosaicAugmentation:
    '''Mosaic augmentation: combine 4 images into one.

    Based on YOLOv4 mosaic, this strengthens detection of small objects
    and improves generalization by forcing the model to learn from
    diverse contextual arrangements.
    '''
    def __init__(self, size=640, border=0):
        self.size = size
        self.border = border

    def __call__(self, images, labels_list):
        s = self.size
        yc, xc = (int(random.uniform(-self.border, 2 * s + self.border))
                  for _ in range(2))
        result_labels = []

        mosaic_img = np.full((s * 2, s * 2, 3), 114, dtype=np.uint8)
        for i, (img, labels) in enumerate(zip(images[:4], labels_list[:4])):
            h, w = img.shape[:2]
            if i == 0:  # top-left
                x1a, y1a, x2a, y2a = max(xc - w, 0), max(yc - h, 0), xc, yc
                x1b, y1b, x2b, y2b = w - (x2a - x1a), h - (y2a - y1a), w, h
            elif i == 1:  # top-right
                x1a, y1a, x2a, y2a = xc, max(yc - h, 0), min(xc + w, s * 2), yc
                x1b, y1b, x2b, y2b = 0, h - (y2a - y1a), min(w, x2a - x1a), h
            elif i == 2:  # bottom-left
                x1a, y1a, x2a, y2a = max(xc - w, 0), yc, xc, min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = w - (x2a - x1a), 0, w, min(y2a - y1a, h)
            elif i == 3:  # bottom-right
                x1a, y1a, x2a, y2a = xc, yc, min(xc + w, s * 2), min(s * 2, yc + h)
                x1b, y1b, x2b, y2b = 0, 0, min(w, x2a - x1a), min(y2a - y1a, h)

            mosaic_img[y1a:y2a, x1a:x2a] = img[y1b:y2b, x1b:x2b]
            padw, padh = x1a - x1b, y1a - y1b
            for label in labels:
                cls, cx, cy, bw, bh = label
                cx = (cx * w + padw) / (x2a - x1a)
                cy = (cy * h + padh) / (y2a - y1a)
                bw = bw * w / (x2a - x1a)
                bh = bh * h / (y2a - y1a)
                if 0 <= cx <= 1 and 0 <= cy <= 1:
                    result_labels.append([cls, cx, cy, bw, bh])

        mosaic_img = cv2.resize(mosaic_img, (s, s))
        return mosaic_img, result_labels


class MixUpAugmentation:
    '''MixUp augmentation: blend two images with weighted sum.

    MixUp creates virtual training examples through convex combinations,
    reducing overfitting and improving model robustness.
    '''
    def __init__(self, alpha=0.5):
        self.alpha = alpha

    def __call__(self, img1, labels1, img2, labels2):
        lam = np.random.beta(self.alpha, self.alpha)
        mixed_img = (lam * img1 + (1 - lam) * img2).astype(np.uint8)
        return mixed_img, labels1 + labels2, lam


class HSVJitter:
    '''HSV color jitter for domain-invariant feature learning.'''
    def __init__(self, hgain=0.015, sgain=0.7, vgain=0.4):
        self.hgain = hgain
        self.sgain = sgain
        self.vgain = vgain

    def __call__(self, img, targets):
        r = np.random.uniform(-1, 1, 3) * [self.hgain, self.sgain, self.vgain] + 1
        hue, sat, val = cv2.split(cv2.cvtColor(img, cv2.COLOR_BGR2HSV))
        x = np.arange(0, 256, dtype=np.int16)
        lut_hue = ((x * r[0]) % 180).astype(np.uint8)
        lut_sat = np.clip(x * r[1], 0, 255).astype(np.uint8)
        lut_val = np.clip(x * r[2], 0, 255).astype(np.uint8)
        img_hsv = cv2.merge((cv2.LUT(hue, lut_hue), cv2.LUT(sat, lut_sat), cv2.LUT(val, lut_val)))
        return cv2.cvtColor(img_hsv, cv2.COLOR_HSV2BGR), targets
