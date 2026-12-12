import argparse
import json
import os
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cutoff", type=float, default=0.25)
    parser.add_argument("--frames", type=int, default=8)
    args = parser.parse_args()
    import h5py
    import hdf5plugin
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    from utils import get_img_preprocessor
    from frequency_filter import filter_imagenet_normalized

    root = Path(os.environ.get("STABLEWM_HOME", str(Path(__file__).resolve().parent.parent / "data"))).expanduser()
    out = root / "frequency_input_checks" / f"cutoff_{args.cutoff:g}"
    out.mkdir(parents=True, exist_ok=True)
    with h5py.File(root / "datasets" / "pusht_expert_train.h5", "r") as f:
        rows = np.sort(np.random.default_rng(2026).choice(len(f["pixels"]), args.frames, replace=False))
        pixels = torch.from_numpy(f["pixels"][rows])
    if pixels.shape[-1] == 3:
        pixels = pixels.permute(0, 3, 1, 2)
    preprocess = get_img_preprocessor(source="pixels", target="pixels", img_size=224)
    normalized = preprocess({"pixels": pixels})["pixels"]
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    arrays = {}
    metrics = {}
    for mode in ("all", "low", "high"):
        x = filter_imagenet_normalized(normalized, mode, args.cutoff) * std + mean
        arrays[mode] = x.numpy()
        ac = x - x.mean(dim=(-2, -1), keepdim=True)
        metrics[mode] = {"mean": float(x.mean()), "rms": float(x.square().mean().sqrt()),
                         "ac_rms": float(ac.square().mean().sqrt()), "min": float(x.min()), "max": float(x.max())}
    residual = arrays["low"] + arrays["high"] - arrays["all"]
    metrics["max_reconstruction_error"] = float(np.abs(residual).max())
    metrics["display_note"] = "HIGH panel only: clip(0.5 + 10 * high, 0, 1). Raw training values are in inputs.npz."
    np.savez_compressed(out / "inputs.npz", rows=rows, **arrays)
    (out / "statistics.json").write_text(json.dumps(metrics, indent=2))
    canvas = Image.new("RGB", (3 * 224, args.frames * 246), "white")
    draw = ImageDraw.Draw(canvas)
    for row in range(args.frames):
        for col, mode in enumerate(("all", "low", "high")):
            x = arrays[mode][row].transpose(1, 2, 0)
            if mode == "high":
                x = 0.5 + 10 * x
            image = Image.fromarray((np.clip(x, 0, 1) * 255).astype(np.uint8))
            canvas.paste(image, (col * 224, row * 246 + 22))
            draw.text((col * 224 + 4, row * 246 + 4), mode.upper(), fill="black")
    canvas.save(out / "input_preview.png")
    print(json.dumps(metrics, indent=2))
    print("Saved:", out)


if __name__ == "__main__":
    main()
