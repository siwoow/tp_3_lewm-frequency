import math


def validate(mode, cutoff, gain=1.0):
    if mode not in ("all", "low", "high"):
        raise ValueError("mode must be all, low, or high")
    if not math.isfinite(cutoff) or not 0 < cutoff <= 1:
        raise ValueError("cutoff must be in (0, 1], as a fraction of axis Nyquist")
    if not math.isfinite(gain) or gain <= 0:
        raise ValueError("gain must be positive and finite")


def numpy_filter(x, mode="all", cutoff=0.25, gain=1.0):
    import numpy as np

    validate(mode, cutoff, gain)
    x = np.asarray(x)
    if x.ndim < 2:
        raise ValueError("expected spatial dimensions H, W at the end")
    if mode == "all":
        return x
    fy = np.fft.fftfreq(x.shape[-2]) / 0.5
    fx = np.fft.fftfreq(x.shape[-1]) / 0.5
    low = np.hypot(fy[:, None], fx[None, :]) <= cutoff
    mask = low if mode == "low" else ~low
    y = np.fft.ifft2(np.fft.fft2(x, axes=(-2, -1)) * mask, axes=(-2, -1)).real
    return y * gain


def torch_filter(x, mode="all", cutoff=0.25, gain=1.0):
    import torch

    validate(mode, cutoff, gain)
    if x.ndim < 2:
        raise ValueError("expected spatial dimensions H, W at the end")
    if mode == "all":
        return x
    with torch.autocast(device_type=x.device.type, enabled=False):
        x = x.float()
        fy = torch.fft.fftfreq(x.shape[-2], device=x.device) / 0.5
        fx = torch.fft.fftfreq(x.shape[-1], device=x.device) / 0.5
        low = torch.hypot(fy[:, None], fx[None, :]) <= cutoff
        mask = low if mode == "low" else ~low
        y = torch.fft.ifft2(torch.fft.fft2(x, dim=(-2, -1)) * mask, dim=(-2, -1)).real
        return y * gain


def filter_imagenet_normalized(x, mode="all", cutoff=0.25, gain=1.0):
    import torch

    validate(mode, cutoff, gain)
    if mode == "all":
        return x
    if x.ndim < 3 or x.shape[-3] != 3:
        raise ValueError("expected (..., 3, H, W) ImageNet-normalized RGB")
    mean = x.new_tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
    std = x.new_tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
    pixels = x.float() * std + mean
    pixels = torch_filter(pixels, mode, cutoff, gain)
    return (pixels - mean) / std
