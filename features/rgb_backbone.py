"""Frozen foreground RGB descriptors on the original pixel grid."""

from functools import lru_cache
import numpy as np
from features.descriptors import FeatureResult


class RGBConfig:
    dimension = 128
    method = "rgb"
    feature_id = "rgb-wrn50_2-imagenet1k-v1-native-layer23-avg3-gaussian128-seed42-v1"


@lru_cache(maxsize=1)
def backbone():
    import torch
    from torchvision.models import wide_resnet50_2, Wide_ResNet50_2_Weights

    net = wide_resnet50_2(weights=Wide_ResNet50_2_Weights.IMAGENET1K_V1)
    net = torch.nn.Sequential(*list(net.children())[:7]).eval().requires_grad_(False)
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    proj = np.random.default_rng(42).standard_normal((128, 1536), dtype=np.float32)
    return net.to(device), torch.from_numpy(proj[:, :, None, None]).to(device)


def extract_rgb(sample):
    import torch
    from torch.nn import functional as F

    net, proj = backbone()

    def forward(device):
        rgb = np.where(sample.input_valid_mask[..., None], sample.rgb, 0)
        x = torch.from_numpy(rgb).to(device).permute(2, 0, 1)[None].float() / 255
        x = (
            x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]
        ) / x.new_tensor([0.229, 0.224, 0.225])[None, :, None, None]
        mid = net[:6](x)
        deep = F.interpolate(
            net[6](mid), size=mid.shape[-2:], mode="bilinear", align_corners=False
        )
        pooled = F.avg_pool2d(torch.cat((mid, deep), 1), 3, 1, 1)
        projected = F.normalize(F.conv2d(pooled, proj.to(device)), dim=1)
        grid = F.interpolate(
            projected, size=sample.image_shape, mode="bilinear", align_corners=False
        )
        return (
            grid.flatten(2)[0, :, torch.as_tensor(sample.pixel_index, device=device)]
            .T.contiguous()
            .cpu()
            .numpy()
        )

    with torch.inference_mode():
        try:
            data = forward(next(net.parameters()).device)
        except NotImplementedError:
            net.cpu()
            data = forward("cpu")
    return FeatureResult(
        data,
        np.ones(len(data), bool),
        RGBConfig.feature_id,
        sample.sample_id,
        sample.preprocess_id,
    )


GRID_STRIDE = 8
GRID_FEATURE_ID = "rgb-wrn50_2-imagenet1k-v1-layer23-avg3-gaussian128-seed42-grid8-v1"


def rgb_feature_grid(rgb: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Same WRN50 layer2+3 descriptor as `extract_rgb`, kept on its native 1/8 grid.

    Used by the fixed-station detector, which works on a pose/scale-normalised canvas: no
    per-pixel upsampling (which only duplicated features 64x) and no contract coupling to
    the original pixel grid. Returns float32 (H/8, W/8, 128), L2-normalised per cell.
    """
    import torch
    from torch.nn import functional as F

    net, proj = backbone()
    img = np.where(mask[..., None], rgb, 0).astype(np.float32) / 255.0

    def forward(device):
        x = torch.from_numpy(img).to(device).permute(2, 0, 1)[None]
        x = (x - x.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / x.new_tensor(
            [0.229, 0.224, 0.225])[None, :, None, None]
        mid = net[:6](x)
        deep = F.interpolate(net[6](mid), size=mid.shape[-2:], mode="bilinear", align_corners=False)
        pooled = F.avg_pool2d(torch.cat((mid, deep), 1), 3, 1, 1)
        out = F.normalize(F.conv2d(pooled, proj.to(device)), dim=1)
        return out[0].permute(1, 2, 0).contiguous().cpu().numpy().astype(np.float32)

    with torch.inference_mode():
        try:
            return forward(next(net.parameters()).device)
        except NotImplementedError:
            net.cpu()
            return forward("cpu")
