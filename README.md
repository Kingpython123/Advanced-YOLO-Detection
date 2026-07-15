# Advanced YOLO Detection

基于 PyTorch 实现的增强版 YOLO 目标检测框架，在 [Ultralytics YOLOv8][ultralytics] (GitHub: 59k+ stars) 的基础上进行了以下增强：

- **多IoU损失函数对比框架**: 支持 GIoU、DIoU、CIoU、EIoU、SIoU 5种变体的统一接口和对比分析
- **注意力机制增强**: 集成 CBAM（通道+空间注意力）、SE、GhostConv 等模块
- **灵敏度引导的通道剪枝**: 基于 L1 范数的结构化剪枝，自动分析每层敏感度并生成最优剪枝计划
- **混合精度训练 (AMP)**: 集成 torch.amp，实现 ~1.4x 训练加速
- **高级数据增强**: 支持 Mosaic（四图拼接）、MixUp（图像混合）、HSV 颜色抖动
- **ONNX 导出与量化**: 支持动态 batch、INT8 量化推理



## 项目结构

`
Advanced-YOLO-Detection/
├── models/           # 模型架构
│   ├── common.py     # Conv, Bottleneck, C3, C2f, SPPF, GhostConv, CBAM, SE
│   ├── yolo.py       # YOLO Detector (FPN + PAN neck)
│   └── head.py       # 检测头 + 分割头
├── utils/            # 工具模块
│   ├── loss.py       # 多IoU损失 + Focal Loss
│   ├── metrics.py    # COCO mAP, 逐类AP, Precision, Recall, F1
│   ├── augment.py    # Mosaic, MixUp, HSV, Albumentations
│   ├── prune.py      # 敏感度分析 + 通道剪枝
│   └── export.py     # AMP训练器 + ONNX导出 + 延迟测试
├── datasets/         # COCO和VOC数据集加载
├── train.py          # 完整训练脚本 (EMA, Cosine LR, 早停)
├── detect.py         # 推理脚本 (图片/视频)
├── eval.py           # 评估 + 基准测试 + IoU对比
└── configs/          # 模型配置文件
`

## 快速开始

`ash
pip install -r requirements.txt

# 训练
python train.py --data /path/to/coco --cfg configs/yolo_s.yaml \
    --epochs 300 --batch-size 16 --box-mode ciou --amp

# 推理
python detect.py --weights runs/train/best.pt --source image.jpg

# 评估 + 基准测试
python eval.py --weights runs/train/best.pt --benchmark --iou-compare --export-onnx
`

[ultralytics]: https://github.com/ultralytics/ultralytics
