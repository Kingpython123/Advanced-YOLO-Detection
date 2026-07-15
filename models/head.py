import torch
import torch.nn as nn

class DetectHead(nn.Module):
    '''YOLO-style detection head with multi-scale output.'''
    def __init__(self, nc=80, anchors=(), ch=(), inplace=True):
        super().__init__()
        self.nc = nc
        self.no = nc + 5  # cls + box
        self.nl = len(anchors)
        self.na = len(anchors[0]) // 2
        self.inplace = inplace
        self.m = nn.ModuleList([
            nn.Conv2d(x, self.no * self.na, 1) for x in ch
        ])

    def forward(self, x):
        z = []
        for i in range(self.nl):
            z.append(self.m[i](x[i]))
        return z


class SegmentHead(nn.Module):
    '''Segmentation head with Proto-mask generation.'''
    def __init__(self, nm=32, npr=256, ch=()):
        super().__init__()
        self.nm = nm
        self.npr = npr
        self.proto = nn.Sequential(
            nn.Conv2d(ch[0], npr, 3, padding=1),
            nn.BatchNorm2d(npr),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(npr, npr, 2, stride=2),
            nn.BatchNorm2d(npr),
            nn.SiLU(inplace=True),
            nn.ConvTranspose2d(npr, nm, 2, stride=2),
            nn.Sigmoid(),
        )

    def forward(self, x):
        return self.proto(x[0])
