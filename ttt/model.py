import timm
import torch
import torch.nn as nn

from . import config as C


class DRNet(nn.Module):
    """timm backbone returning pooled features + an explicit dropout head.

    The dropout lives only in the head, so MC-Dropout can run the backbone once and sample
    the head many times (exact, ~30x cheaper). The web app reproduces the head in JavaScript.
    """

    def __init__(self, backbone="effb0", p_drop=C.P_DROP, pretrained=True):
        super().__init__()
        self.backbone_name = backbone
        self.backbone = timm.create_model(C.BACKBONES[backbone]["timm_name"], pretrained=pretrained,
                                          num_classes=0, drop_rate=0.0)
        self.head = nn.Sequential(nn.Dropout(p_drop), nn.Linear(self.backbone.num_features, 5))

    def forward(self, x):
        return self.head(self.backbone(x))


def ckpt_path(backbone, seed, ckpt_dir=None):
    from pathlib import Path
    d = Path(ckpt_dir) if ckpt_dir else C.locate("checkpoints")
    return d / f"{backbone}_seed{seed}.pth"


def load_model(backbone, seed, device="cuda", ckpt_dir=None):
    m = DRNet(backbone, pretrained=False).to(device)
    m.load_state_dict(torch.load(ckpt_path(backbone, seed, ckpt_dir), map_location=device))
    return m.eval()
