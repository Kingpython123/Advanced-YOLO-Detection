'''YOLO-style Object Detector with FPN + PAN Neck'''
import torch
import torch.nn as nn
import yaml
from pathlib import Path
from .common import Conv, C3, C2f, SPPF, Focus, Concat
from .head import DetectHead, SegmentHead


class YOLODetector(nn.Module):
    def __init__(self, cfg='yolo_s.yaml', ch=3, nc=None, verbose=True):
        super().__init__()
        self.yaml = self._load_cfg(cfg)
        if nc and nc != self.yaml['nc']:
            self.yaml['nc'] = nc
        self.model, self.save = self._parse_model(self.yaml, ch)
        self.names = {i: f'class_{i}' for i in range(self.yaml['nc'])}
        self.inplace = self.yaml.get('inplace', True)
        self._initialize_biases()

    def _load_cfg(self, cfg):
        if isinstance(cfg, dict):
            return cfg
        path = Path(__file__).parent.parent / 'configs' / cfg
        if path.exists():
            with open(path) as f:
                return yaml.safe_load(f)
        return self._get_default_cfg(cfg)

    def _get_default_cfg(self, variant='s'):
        scales = {'n': [0.33, 0.25, 2.0], 's': [0.50, 0.50, 2.0],
                  'm': [0.67, 0.75, 1.5], 'l': [1.00, 1.00, 1.0],
                  'x': [1.33, 1.25, 1.0]}
        gd, gw, max_channels = scales.get(variant, scales['s'])
        return {
            'nc': 80, 'depth_multiple': gd, 'width_multiple': gw,
            'max_channels': max_channels, 'anchors': 3,
        }

    def _parse_model(self, d, ch):
        anchors, nc, gd, gw = d.get('anchors', 3), d['nc'], d['depth_multiple'], d['width_multiple']
        na = anchors if isinstance(anchors, int) else len(anchors[0]) // 2
        no = na * (nc + 5)

        layers, save, c2 = [], [], ch
        backbone = [
            [-1, 1, Conv, [64, 6, 2, 2]],       # 0-P1/2
            [-1, 1, Conv, [128, 3, 2]],          # 1-P2/4
            [-1, 3, C2f, [128, True]],           # 2
            [-1, 1, Conv, [256, 3, 2]],          # 3-P3/8
            [-1, 6, C2f, [256, True]],           # 4
            [-1, 1, Conv, [512, 3, 2]],          # 5-P4/16
            [-1, 6, C2f, [512, True]],           # 6
            [-1, 1, Conv, [1024, 3, 2]],         # 7-P5/32
            [-1, 3, C2f, [1024, True]],          # 8
            [-1, 1, SPPF, [1024, 5]],            # 9
        ]
        head = [
            [-1, 1, nn.Upsample, [None, 2, 'nearest']],  # 10
            [[-1, 6], 1, Concat, [1]],                    # 11 cat P4
            [-1, 3, C2f, [512, False]],                   # 12

            [-1, 1, nn.Upsample, [None, 2, 'nearest']],  # 13
            [[-1, 4], 1, Concat, [1]],                    # 14 cat P3
            [-1, 3, C2f, [256, False]],                   # 15 (P3/8-small)

            [-1, 1, Conv, [256, 3, 2]],                   # 16
            [[-1, 12], 1, Concat, [1]],                   # 17 cat P4
            [-1, 3, C2f, [512, False]],                   # 18 (P4/16-medium)

            [-1, 1, Conv, [512, 3, 2]],                   # 19
            [[-1, 9], 1, Concat, [1]],                    # 20 cat P5
            [-1, 3, C2f, [1024, False]],                  # 21 (P5/32-large)
        ]
        detect = [[[15, 18, 21], 1, DetectHead, [nc, anchors]]]

        all_layers = backbone + head + detect
        for i, (f, n, m, args) in enumerate(all_layers):
            n = max(round(n * gd), 1) if n > 1 else n
            if m in [Conv, C2f, C3, SPPF, Focus]:
                c1, c2 = ch[f[0] if isinstance(f, list) else f], args[0]
                c2 = min(int(c2 * gw), d.get('max_channels', float('inf')))
                args = [c1, c2, *args[1:]]
            elif m is nn.Upsample:
                args = [c2, *args[1:]]
            elif m is Concat:
                c2 = sum(ch[x] for x in f)
            elif m is DetectHead:
                args.append([ch[x] for x in f])
            if isinstance(args[0], int):
                args[0] = min(args[0], d.get('max_channels', float('inf')))

            m_ = m(*args) if m not in [DetectHead, SegmentHead] else m(*args)
            layers.append(m_)
            ch.append(c2)
            save.extend(x % i for x in ([f] if isinstance(f, int) else f) if x != -1)

        return nn.Sequential(*layers), sorted(save)

    def _initialize_biases(self):
        for m in self.model:
            if isinstance(m, DetectHead):
                for mi, s in zip(m.m, [8.0, 16.0, 32.0]):
                    b = mi.bias.view(m.na, -1)
                    b.data[:, 4] += math.log(8 / (640 / s) ** 2)
                    b.data[:, 5:] += math.log(0.6 / (m.nc - 0.999999))
                    mi.bias = nn.Parameter(b.view(-1), requires_grad=True)

    def forward(self, x, augment=False, profile=False):
        y, dt = [], []
        for m in self.model:
            if m.f != -1:
                x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
            x = m(x)
            y.append(x if m.i in self.save else None)
        return x

    def fuse(self):
        '''Fuse Conv+Bn layers into a single Conv2d for inference speedup.'''
        for m in self.model:
            if hasattr(m, 'conv') and hasattr(m, 'bn'):
                m.conv = self._fuse_conv_bn(m.conv, m.bn)
                delattr(m, 'bn')
                m.forward = m.forward_fuse
        return self

    @staticmethod
    def _fuse_conv_bn(conv, bn):
        fused = nn.Conv2d(conv.in_channels, conv.out_channels,
                          conv.kernel_size, conv.stride,
                          conv.padding, conv.dilation,
                          conv.groups, bias=True)
        w_conv = conv.weight.clone()
        w_bn = bn.weight / (bn.running_var + bn.eps).sqrt()
        fused.weight.data = w_conv * w_bn.reshape(-1, 1, 1, 1)
        fused.bias.data = bn.bias - bn.running_mean * w_bn + w_bn * (conv.bias if conv.bias is not None else 0)
        return fused


def build_model(cfg='yolo_s.yaml', nc=80, pretrained=True, device='cpu', fuse=True):
    '''Factory: build and optionally fuse the model.'''
    model = YOLODetector(cfg=cfg, nc=nc)
    if pretrained:
        model.apply(_init_weights)
    if fuse:
        model.fuse()
    return model.to(device)


def _init_weights(m):
    if isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
    elif isinstance(m, nn.BatchNorm2d):
        m.eps = 1e-3; m.momentum = 0.03
