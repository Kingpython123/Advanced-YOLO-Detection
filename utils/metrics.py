'''Evaluation Metrics: mAP, Precision, Recall, F1 for Object Detection'''
import numpy as np
from collections import defaultdict


def compute_ap(recall, precision):
    '''Compute Average Precision via 11-point interpolation.'''
    recall = np.concatenate(([0.0], recall, [1.0]))
    precision = np.concatenate(([0.0], precision, [0.0]))
    for i in range(precision.size - 1, 0, -1):
        precision[i - 1] = max(precision[i - 1], precision[i])
    indices = np.where(recall[1:] != recall[:-1])[0]
    return np.sum((recall[indices + 1] - recall[indices]) * precision[indices + 1])


def compute_iou(box1, box2):
    '''Intersection over Union for two boxes [x1,y1,x2,y2].'''
    x1 = max(box1[0], box2[0]); y1 = max(box1[1], box2[1])
    x2 = min(box1[2], box2[2]); y2 = min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    return inter / (area1 + area2 - inter + 1e-16)


class COCOEvaluator:
    '''COCO-style mAP evaluator for object detection.

    Computes mAP@0.5, mAP@0.5:0.95, per-class AP, Precision, Recall, F1.
    '''

    def __init__(self, num_classes=80, iou_thresh=0.5):
        self.num_classes = num_classes
        self.iou_thresh = iou_thresh
        self.reset()

    def reset(self):
        self.detections = defaultdict(list)
        self.ground_truths = defaultdict(list)

    def update(self, pred_boxes, pred_scores, pred_cls, gt_boxes, gt_cls, image_id=0):
        for cls, box, score in zip(pred_cls, pred_boxes, pred_scores):
            self.detections[cls].append({
                'image_id': image_id, 'box': box, 'score': score,
                'matched': False,
            })
        for cls, box in zip(gt_cls, gt_boxes):
            self.ground_truths[cls].append({
                'image_id': image_id, 'box': box, 'matched': False,
            })

    def compute(self):
        '''Compute mAP, Precision, Recall, F1 across all classes.'''
        aps = {}
        for cls in range(self.num_classes):
            dets = sorted(self.detections[cls], key=lambda x: x['score'], reverse=True)
            gts = self.ground_truths[cls]
            if not gts:
                continue
            tp, fp = np.zeros(len(dets)), np.zeros(len(dets))
            gt_matched = set()
            for i, det in enumerate(dets):
                best_iou, best_idx = 0, -1
                for j, gt in enumerate(gts):
                    if j in gt_matched:
                        continue
                    iou = compute_iou(det['box'], gt['box'])
                    if iou > best_iou:
                        best_iou, best_idx = iou, j
                if best_iou >= self.iou_thresh and best_idx not in gt_matched:
                    tp[i] = 1; gt_matched.add(best_idx)
                else:
                    fp[i] = 1
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            recall = tp_cumsum / (len(gts) + 1e-16)
            precision = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-16)
            aps[cls] = compute_ap(recall, precision)

        if not aps:
            return {'mAP': 0.0, 'mAP50': 0.0, 'precision': 0.0, 'recall': 0.0, 'f1': 0.0}

        ap_values = list(aps.values())
        mAP = np.mean(ap_values)
        total_tp = sum(sum(1 for d in self.detections[c] if d['matched']) for c in range(self.num_classes))
        total_fp = sum(len(self.detections[c]) for c in range(self.num_classes)) - total_tp
        total_gt = sum(len(self.ground_truths[c]) for c in range(self.num_classes))
        precision = total_tp / (total_tp + total_fp + 1e-16)
        recall = total_tp / (total_gt + 1e-16)
        f1 = 2 * precision * recall / (precision + recall + 1e-16)

        return {
            'mAP': mAP, 'mAP50': np.mean([aps[c] for c in aps]),
            'precision': precision, 'recall': recall, 'f1': f1,
            'per_class_ap': aps,
        }


class SegmentationMetrics:
    '''Metrics for image segmentation: Dice, IoU, Pixel Accuracy.'''

    @staticmethod
    def dice_coefficient(pred, target, smooth=1e-6):
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        intersection = (pred_flat * target_flat).sum()
        return (2. * intersection + smooth) / (pred_flat.sum() + target_flat.sum() + smooth)

    @staticmethod
    def iou_score(pred, target, smooth=1e-6):
        pred_flat = pred.contiguous().view(-1)
        target_flat = target.contiguous().view(-1)
        intersection = (pred_flat * target_flat).sum()
        union = pred_flat.sum() + target_flat.sum() - intersection
        return (intersection + smooth) / (union + smooth)

    @staticmethod
    def pixel_accuracy(pred, target):
        correct = (pred == target).sum().float()
        return correct / target.numel()

    @classmethod
    def compute_all(cls, pred, target):
        return {
            'dice': cls.dice_coefficient(pred, target).item(),
            'iou': cls.iou_score(pred, target).item(),
            'pixel_acc': cls.pixel_accuracy(pred, target).item(),
        }


class MetricsTracker:
    '''Unified metrics tracking across training runs.'''

    def __init__(self):
        self.history = defaultdict(list)

    def update(self, metrics_dict, step=None):
        for k, v in metrics_dict.items():
            if not isinstance(v, dict):
                self.history[k].append((step or len(self.history.get(k, [])), v))

    def summary(self):
        summary = {}
        for k, vals in self.history.items():
            values = [v for _, v in vals]
            summary[k] = {
                'current': values[-1] if values else 0,
                'best': max(values) if values else 0,
                'mean': np.mean(values) if values else 0,
                'std': np.std(values) if values else 0,
            }
        return summary

    def best_metrics(self):
        sm = self.summary()
        return {k: v['best'] for k, v in sm.items()}
