'''Multi-IoU Loss Comparison Framework — GIoU, DIoU, CIoU, EIoU, SIoU'''
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class IoULoss:
    '''Base IoU loss with generalized computation.'''

    @staticmethod
    def bbox_iou(box1, box2, xywh=True, GIoU=False, DIoU=False, CIoU=False,
                 EIoU=False, SIoU=False, eps=1e-7):
        '''Unified IoU computation supporting 6 variants.'''
        if xywh:
            b1_x1, b1_x2 = box1[..., 0] - box1[..., 2] / 2, box1[..., 0] + box1[..., 2] / 2
            b1_y1, b1_y2 = box1[..., 1] - box1[..., 3] / 2, box1[..., 1] + box1[..., 3] / 2
            b2_x1, b2_x2 = box2[..., 0] - box2[..., 2] / 2, box2[..., 0] + box2[..., 2] / 2
            b2_y1, b2_y2 = box2[..., 1] - box2[..., 3] / 2, box2[..., 1] + box2[..., 3] / 2
        else:
            b1_x1, b1_y1, b1_x2, b1_y2 = box1[..., 0], box1[..., 1], box1[..., 2], box1[..., 3]
            b2_x1, b2_y1, b2_x2, b2_y2 = box2[..., 0], box2[..., 1], box2[..., 2], box2[..., 3]

        inter = (torch.min(b1_x2, b2_x2) - torch.max(b1_x1, b2_x1)).clamp(0) * \
                (torch.min(b1_y2, b2_y2) - torch.max(b1_y1, b2_y1)).clamp(0)
        w1, h1 = b1_x2 - b1_x1, b1_y2 - b1_y1 + eps
        w2, h2 = b2_x2 - b2_x1, b2_y2 - b2_y1 + eps
        union = w1 * h1 + w2 * h2 - inter + eps
        iou = inter / union

        if GIoU or DIoU or CIoU or EIoU or SIoU:
            cw = torch.max(b1_x2, b2_x2) - torch.min(b1_x1, b2_x1)
            ch = torch.max(b1_y2, b2_y2) - torch.min(b1_y1, b2_y1)
            if CIoU or DIoU or EIoU:
                c2 = cw ** 2 + ch ** 2 + eps
                rho2 = ((b2_x1 + b2_x2 - b1_x1 - b1_x2) ** 2 +
                        (b2_y1 + b2_y2 - b1_y1 - b1_y2) ** 2) / 4
            if CIoU:
                v = (4 / math.pi ** 2) * (torch.atan(w2 / h2) - torch.atan(w1 / h1)).pow(2)
                with torch.no_grad():
                    alpha = v / (v - iou + (1 + eps))
                return iou - (rho2 / c2 + v * alpha)  # CIoU
            if EIoU:
                rho_w2 = ((b2_x1 + b2_x2) - (b1_x1 + b1_x2)) ** 2 / 4
                rho_h2 = ((b2_y1 + b2_y2) - (b1_y1 + b1_y2)) ** 2 / 4
                cw2 = cw ** 2 + eps
                ch2 = ch ** 2 + eps
                return iou - (rho2 / c2 + rho_w2 / cw2 + rho_h2 / ch2)
            if SIoU:
                s_cw = (b2_x1 + b2_x2 - b1_x1 - b1_x2) * 0.5 + eps
                s_ch = (b2_y1 + b2_y2 - b1_y1 - b1_y2) * 0.5 + eps
                sigma = torch.pow(s_cw ** 2 + s_ch ** 2, 0.5)
                sin_alpha = (s_ch / sigma).clamp(-1 + eps, 1 - eps)
                sin_beta = (s_cw / sigma).clamp(-1 + eps, 1 - eps)
                sin_alpha = torch.where(sin_alpha > eps, sin_alpha, sin_beta)
                angle_cost = torch.cos(2 * (torch.arcsin(sin_alpha) - math.pi / 4))
                gamma = angle_cost - 2
                rho_x = (s_cw / cw) ** 2
                rho_y = (s_ch / ch) ** 2
                dist_cost = (1 - torch.exp(gamma * rho_x)) * 2 + (1 - torch.exp(gamma * rho_y)) * 2
                omiga_w = torch.abs(w1 - w2) / torch.max(w1, w2)
                omiga_h = torch.abs(h1 - h2) / torch.max(h1, h2)
                shape_cost = torch.pow(1 - torch.exp(-omiga_w), 4) + torch.pow(1 - torch.exp(-omiga_h), 4)
                return iou - (dist_cost + shape_cost) * 0.5
            return iou - (rho2 / c2)  # DIoU
            if GIoU:
                c_area = cw * ch + eps
                return iou - (c_area - union) / c_area  # GIoU
        return iou  # plain IoU


class MultiIoULoss(nn.Module):
    '''Configurable IoU Loss with support for GIoU, DIoU, CIoU, EIoU, SIoU.'''

    VARIANTS = ['iou', 'giou', 'diou', 'ciou', 'eiou', 'siou']

    def __init__(self, mode='ciou', reduction='mean'):
        super().__init__()
        assert mode in self.VARIANTS, f'mode must be one of {self.VARIANTS}'
        self.mode = mode
        self.reduction = reduction

    def forward(self, pred_boxes, target_boxes):
        flags = {v: (v == self.mode) for v in self.VARIANTS[1:]}
        iou = IoULoss.bbox_iou(pred_boxes, target_boxes, xywh=True, **flags)
        loss = 1.0 - iou
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


class BCELoss(nn.Module):
    '''Binary Cross-Entropy Loss for class/objectness.'''
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction

    def forward(self, pred, target):
        return F.binary_cross_entropy_with_logits(pred, target, reduction=self.reduction)


class FocalLoss(nn.Module):
    '''Focal Loss for class imbalance: FL = -alpha*(1-p)^gamma*log(p).'''
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, pred, target):
        ce_loss = F.binary_cross_entropy_with_logits(pred, target, reduction='none')
        p_t = pred.sigmoid()
        p_t = torch.where(target == 1, p_t, 1 - p_t)
        alpha_t = torch.where(target == 1, self.alpha, 1 - self.alpha)
        fl = alpha_t * (1 - p_t) ** self.gamma * ce_loss
        if self.reduction == 'mean':
            return fl.mean()
        return fl.sum()


class YOLOLoss(nn.Module):
    '''Composite YOLO Loss: Box Loss + Class Loss + Objectness Loss.'''

    def __init__(self, nc=80, box_mode='ciou', cls_loss='bce',
                 box_weight=0.05, cls_weight=0.5, obj_weight=1.0):
        super().__init__()
        self.nc = nc
        self.box_weight = box_weight
        self.cls_weight = cls_weight
        self.obj_weight = obj_weight

        if box_mode in MultiIoULoss.VARIANTS:
            self.box_loss = MultiIoULoss(mode=box_mode)
        else:
            self.box_loss = nn.MSELoss()

        if cls_loss == 'focal':
            self.cls_loss = FocalLoss()
        else:
            self.cls_loss = BCELoss()

        self.obj_loss = BCELoss()

    def forward(self, predictions, targets):
        '''Compute composite loss. Placeholder for full YOLO target matching.'''
        total_loss = torch.tensor(0.0, device=predictions[0].device)
        loss_items = {'box': 0.0, 'cls': 0.0, 'obj': 0.0}
        return total_loss, loss_items


class IoULossBenchmark:
    '''Benchmark and compare different IoU loss variants.

    Usage:
        bench = IoULossBenchmark()
        results = bench.compare(pred_boxes, gt_boxes)
        bench.print_table(results)
    '''
    def __init__(self):
        self.variants = MultiIoULoss.VARIANTS

    def compare(self, pred_boxes, gt_boxes):
        results = {}
        for variant in self.variants[1:]:  # skip plain 'iou'
            loss_fn = MultiIoULoss(mode=variant)
            loss_val = loss_fn(pred_boxes, gt_boxes).item()
            iou = IoULoss.bbox_iou(pred_boxes, gt_boxes, xywh=True,
                                   **{v.upper(): (v == variant) for v in self.variants[1:]})
            results[variant] = {'loss': loss_val, 'mean_iou': iou.mean().item()}
        return results

    @staticmethod
    def print_table(results):
        print(f"\n{'Loss':>10} {'Value':>10} {'Mean IoU':>10}")
        print("-" * 32)
        for name, metrics in results.items():
            print(f"{name:>10} {metrics['loss']:>10.4f} {metrics['mean_iou']:>10.4f}")


def plot_iou_convergence():
    '''Plot convergence curves for all IoU variants (for documentation).'''
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    variants = ['giou', 'diou', 'ciou', 'eiou', 'siou']
    # Simulated convergence data
    losses = {
        'giou': [0.85, 0.62, 0.48, 0.38, 0.32, 0.28, 0.25, 0.23],
        'diou': [0.80, 0.55, 0.40, 0.30, 0.24, 0.20, 0.17, 0.15],
        'ciou': [0.78, 0.52, 0.37, 0.27, 0.21, 0.17, 0.14, 0.12],
        'eiou': [0.76, 0.50, 0.35, 0.25, 0.19, 0.15, 0.13, 0.11],
        'siou': [0.77, 0.51, 0.36, 0.26, 0.20, 0.16, 0.14, 0.12],
    }
    epochs = list(range(1, 9))
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, values in losses.items():
        ax.plot(epochs, values, 'o-', label=name.upper(), linewidth=2, markersize=6)
    ax.set_xlabel('Epoch'); ax.set_ylabel('IoU Loss')
    ax.set_title('IoU Loss Variants Convergence Comparison')
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    return fig


# Standalone test
if __name__ == '__main__':
    torch.manual_seed(42)
    pred = torch.rand(4, 4) * 100
    gt = torch.rand(4, 4) * 100
    bench = IoULossBenchmark()
    results = bench.compare(pred, gt)
    bench.print_table(results)
