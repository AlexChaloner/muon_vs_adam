"""CIFAR-10 variant of ResNet-18.

Differences from the ImageNet version:
  - First conv: 3x3 stride-1 (not 7x7 stride-2)
  - No initial MaxPool
  - Average pool at end before classifier

These changes preserve spatial resolution on 32x32 inputs.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out += self.shortcut(x)
        return F.relu(out)


class ResNet(nn.Module):
    def __init__(self, block, num_blocks, num_classes=10):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, padding=1, bias=False)  # CIFAR: 3x3, no stride
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(block, 64, num_blocks[0], stride=1)
        self.layer2 = self._make_layer(block, 128, num_blocks[1], stride=2)
        self.layer3 = self._make_layer(block, 256, num_blocks[2], stride=2)
        self.layer4 = self._make_layer(block, 512, num_blocks[3], stride=2)
        self.classifier = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, planes, num_blocks, stride):
        layers = [block(self.in_planes, planes, stride)]
        self.in_planes = planes * block.expansion
        for _ in range(1, num_blocks):
            layers.append(block(self.in_planes, planes))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = F.relu(self.bn1(self.conv1(x)))
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return self.classifier(x)


def resnet18_cifar(num_classes: int = 10) -> ResNet:
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


def get_muon_param_groups(model: nn.Module):
    """
    Split parameters into two groups for Muon:
      - muon_params: 2D weight matrices (conv and linear hidden layers)
      - adamw_params: everything else (biases, BN params, classifier head)

    The classifier head is excluded from Muon because it's the output projection
    and is typically best tuned with AdamW.
    """
    muon_params = []
    adamw_params = []
    for name, p in model.named_parameters():
        # Conv weights (4D) and hidden linear weights (2D), excluding classifier
        is_2d_weight = p.ndim >= 2 and "classifier" not in name and "bn" not in name
        if is_2d_weight:
            muon_params.append(p)
        else:
            adamw_params.append(p)
    return muon_params, adamw_params


if __name__ == "__main__":
    model = resnet18_cifar()
    muon_p, adamw_p = get_muon_param_groups(model)
    total = sum(p.numel() for p in model.parameters())
    muon_n = sum(p.numel() for p in muon_p)
    adamw_n = sum(p.numel() for p in adamw_p)
    print(f"Total params:      {total:,}")
    print(f"Muon params:       {muon_n:,}  ({100*muon_n/total:.1f}%)")
    print(f"AdamW params:      {adamw_n:,}  ({100*adamw_n/total:.1f}%)")
    x = torch.randn(2, 3, 32, 32)
    print(f"Output shape:      {model(x).shape}")
