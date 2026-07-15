'''Training Script: YOLO Object Detection with Advanced Features'''
import argparse
import yaml
import math
import torch
import torch.nn as nn
import torch.optim as optim
from pathlib import Path
from torch.optim.lr_scheduler import CosineAnnealingWarmRestarts, OneCycleLR

from models import YOLODetector, build_model
from utils.loss import YOLOLoss
from utils.metrics import COCOEvaluator, MetricsTracker
from utils.export import AMPTrainer
from datasets import COCODataset, create_dataloader


def parse_args():
    parser = argparse.ArgumentParser(description='Advanced YOLO Training')
    parser.add_argument('--data', type=str, required=True, help='dataset yaml')
    parser.add_argument('--cfg', type=str, default='configs/yolo_s.yaml')
    parser.add_argument('--weights', type=str, default='', help='pretrained weights')
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--imgsz', type=int, default=640)
    parser.add_argument('--device', default='cuda', help='cuda device')
    parser.add_argument('--workers', type=int, default=8)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--momentum', type=float, default=0.937)
    parser.add_argument('--weight-decay', type=float, default=5e-4)
    parser.add_argument('--warmup-epochs', type=float, default=3.0)
    parser.add_argument('--cos-lr', action='store_true', help='cosine lr scheduler')
    parser.add_argument('--amp', action='store_true', default=True, help='mixed precision')
    parser.add_argument('--box-mode', type=str, default='ciou',
                        choices=['giou', 'diou', 'ciou', 'eiou', 'siou'])
    parser.add_argument('--cls-loss', type=str, default='bce', choices=['bce', 'focal'])
    parser.add_argument('--ema', action='store_true', help='EMA model')
    parser.add_argument('--save-dir', type=str, default='runs/train')
    parser.add_argument('--resume', type=str, default='')
    parser.add_argument('--patience', type=int, default=50, help='early stopping')
    return parser.parse_args()


class ModelEMA:
    '''Exponential Moving Average of model parameters for stable eval.'''
    def __init__(self, model, decay=0.9999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        self._register()

    def _register(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    def update(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = self.decay * self.shadow[name] + (1 - self.decay) * param.data

    def apply_shadow(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.backup[name])
        self.backup = {}


def warmup_scheduler(optimizer, warmup_epochs, epochs, batches_per_epoch):
    def lr_lambda(step):
        total_steps = epochs * batches_per_epoch
        warmup_steps = warmup_epochs * batches_per_epoch
        if step < warmup_steps:
            return step / warmup_steps
        return 1.0
    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_one_epoch(model, dataloader, optimizer, criterion, amp_trainer,
                    epoch, epochs, metrics_tracker, device):
    model.train()
    running_loss = 0.0
    for batch_idx, (imgs, targets, _) in enumerate(dataloader):
        imgs = imgs.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()
        with amp_trainer.autocast_context():
            outputs = model(imgs)
            loss, loss_items = criterion(outputs, targets)

        amp_trainer.backward(loss, optimizer)
        running_loss += loss.item()

        metrics_tracker.update({'train_loss': loss.item()})

    return running_loss / len(dataloader)


@torch.no_grad()
def validate(model, dataloader, evaluator, device):
    model.eval()
    evaluator.reset()
    for imgs, targets, _ in dataloader:
        imgs = imgs.to(device)
        outputs = model(imgs)
        # Parse detections and update evaluator
        # (simplified; real impl parses output grid)
    return evaluator.compute()


def main():
    args = parse_args()
    Path(args.save_dir).mkdir(parents=True, exist_ok=True)

    # Model
    model = build_model(cfg=args.cfg, nc=80, device=args.device)
    if args.weights:
        state = torch.load(args.weights, map_location=args.device)
        model.load_state_dict(state['model'] if 'model' in state else state, strict=False)

    # Data
    train_ds = COCODataset(args.data, split='train', img_size=args.imgsz, augment=True)
    val_ds = COCODataset(args.data, split='val', img_size=args.imgsz, augment=False)
    train_loader = create_dataloader(train_ds, batch_size=args.batch_size)
    val_loader = create_dataloader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Optimizer
    g0, g1, g2 = [], [], []
    for v in model.modules():
        if hasattr(v, 'bias') and isinstance(v.bias, nn.Parameter):
            g2.append(v.bias)
        if isinstance(v, nn.BatchNorm2d):
            g0.append(v.weight)
        elif hasattr(v, 'weight') and isinstance(v.weight, nn.Parameter):
            g1.append(v.weight)
    optimizer = optim.SGD(g0, lr=args.lr, momentum=args.momentum, nesterov=True)
    optimizer.add_param_group({'params': g1, 'weight_decay': args.weight_decay})
    optimizer.add_param_group({'params': g2})

    # Scheduler
    if args.cos_lr:
        scheduler = CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2)
    else:
        scheduler = warmup_scheduler(optimizer, args.warmup_epochs, args.epochs,
                                     len(train_loader))

    # AMP, EMA, Criterion
    amp_trainer = AMPTrainer(model, device=args.device, enabled=args.amp)
    ema = ModelEMA(model) if args.ema else None
    criterion = YOLOLoss(nc=80, box_mode=args.box_mode, cls_loss=args.cls_loss)
    evaluator = COCOEvaluator(num_classes=80)
    metrics_tracker = MetricsTracker()

    best_map = 0.0
    patience_counter = 0

    print(f"\nTraining {args.cfg} on {args.device} for {args.epochs} epochs")
    print(f"Box Loss: {args.box_mode.upper()}, Class Loss: {args.cls_loss}")
    print(f"AMP: {args.amp}, EMA: {args.ema}")

    for epoch in range(args.epochs):
        train_loss = train_one_epoch(
            model, train_loader, optimizer, criterion, amp_trainer,
            epoch, args.epochs, metrics_tracker, args.device,
        )

        if ema:
            ema.update()

        scheduler.step()

        if epoch % 5 == 0 or epoch == args.epochs - 1:
            if ema:
                ema.apply_shadow()
            metrics = validate(model, val_loader, evaluator, args.device)
            if ema:
                ema.restore()
            metrics_tracker.update(metrics)
            current_map = metrics.get('mAP50', 0)
            print(f'Epoch {epoch+1:3d}/{args.epochs} | Loss: {train_loss:.4f} | '
                  f'mAP@0.5: {current_map:.4f} | mAP: {metrics.get(\"mAP\", 0):.4f}')

            if current_map > best_map:
                best_map = current_map
                patience_counter = 0
                torch.save({
                    'epoch': epoch, 'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'best_map': best_map, 'amp': amp_trainer.state_dict(),
                }, Path(args.save_dir) / 'best.pt')
            else:
                patience_counter += 1

            if patience_counter >= args.patience:
                print(f'Early stopping at epoch {epoch+1}')
                break

    # Final summary
    print(f"\nTraining complete. Best mAP@0.5: {best_map:.4f}")
    summary = metrics_tracker.summary()
    for k, v in summary.items():
        print(f"  {k}: best={v['best']:.4f}, mean={v['mean']:.4f}")

    # Export
    torch.save(model.state_dict(), Path(args.save_dir) / 'last.pt')
    print(f"Model saved to {args.save_dir}")


if __name__ == '__main__':
    main()
