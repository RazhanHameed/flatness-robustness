"""WideResNet-28-4 for CIFAR with scaling support."""

import torch.nn as nn
from torch import Tensor

from flatness.models.base import ScalableModel


class WideBasicBlock(nn.Module):
    """Wide basic block for WideResNet."""

    def __init__(self, in_planes: int, planes: int, dropout_rate: float, stride: int = 1) -> None:
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, kernel_size=3, padding=1, bias=False)
        self.dropout = nn.Dropout(p=dropout_rate) if dropout_rate > 0 else nn.Identity()
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Conv2d(in_planes, planes, kernel_size=1, stride=stride, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        out = self.dropout(self.conv1(self.relu(self.bn1(x))))
        out = self.conv2(self.relu(self.bn2(out)))
        out += self.shortcut(x)
        return out


class WideResNet284(ScalableModel):
    """
    WideResNet-28-4 for CIFAR datasets.

    Depth=28, Width factor=4, resulting in 36.5M parameters.
    """

    def __init__(self, num_classes: int = 10, dropout_rate: float = 0.0) -> None:
        super().__init__()
        depth = 28
        widen_factor = 4

        n_channels = [16, 16 * widen_factor, 32 * widen_factor, 64 * widen_factor]
        assert (depth - 4) % 6 == 0, "Depth should be 6n+4"
        n = (depth - 4) // 6

        self.conv1 = nn.Conv2d(3, n_channels[0], kernel_size=3, stride=1, padding=1, bias=False)
        self.in_planes = n_channels[0]

        self.layer1 = self._make_layer(n_channels[1], n, dropout_rate, stride=1)
        self.layer2 = self._make_layer(n_channels[2], n, dropout_rate, stride=2)
        self.layer3 = self._make_layer(n_channels[3], n, dropout_rate, stride=2)

        self.bn1 = nn.BatchNorm2d(n_channels[3])
        self.relu = nn.ReLU(inplace=True)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self._fc = nn.Linear(n_channels[3], num_classes)

        self._init_weights()

    def _make_layer(
        self, planes: int, num_blocks: int, dropout_rate: float, stride: int
    ) -> nn.Sequential:
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for s in strides:
            layers.append(WideBasicBlock(self.in_planes, planes, dropout_rate, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def _init_weights(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight)
                nn.init.constant_(m.bias, 0)

    @property
    def fc(self) -> nn.Linear:
        return self._fc

    def get_features(self, x: Tensor) -> Tensor:
        out = self.conv1(x)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.relu(self.bn1(out))
        out = self.avgpool(out)
        out = out.view(out.size(0), -1)
        return out

    def forward_with_features(self, x: Tensor) -> tuple[Tensor, Tensor]:
        features = self.get_features(x)
        logits = self._fc(features)
        return logits, features

    def forward(self, x: Tensor) -> Tensor:
        features = self.get_features(x)
        return self._fc(features)
