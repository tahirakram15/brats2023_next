import torch.nn as nn
from monai.networks.nets import SegResNet


def build_segresnet() -> nn.Module:
    return SegResNet(
        spatial_dims=3,
        init_filters=16,
        in_channels=4,
        out_channels=4,
        dropout_prob=0.2,
    )
