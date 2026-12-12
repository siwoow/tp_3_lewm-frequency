import argparse
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import subprocess
import sys


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--with-data", action="store_true")
    parser.add_argument("--with-env", action="store_true")
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    if not (root / "train.py").exists():
        raise SystemExit("Copy package Python files into ~/leworldmodel/le-wm first.")
    os.environ.pop("PYTHONPATH", None)
    os.environ.pop("PYTHONHOME", None)
    os.environ.setdefault("STABLEWM_HOME", str(root.parent / "data"))
    os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
    print("Python:", sys.executable, flush=True)
    versions = {}
    for package in ["torch", "torchvision", "stable-worldmodel", "stable-pretraining", "transformers"]:
        versions[package] = importlib.metadata.version(package)
    print(json.dumps(versions, indent=2), flush=True)
    subprocess.run([sys.executable, "test_frequency.py"], cwd=root, check=True)
    import torch
    import stable_worldmodel as swm
    import stable_pretraining as spt
    from hydra import compose, initialize_config_dir
    from hydra.utils import instantiate
    from omegaconf import OmegaConf, open_dict
    from frequency_model import FrequencyJEPA

    if not torch.cuda.is_available():
        raise SystemExit("CUDA unavailable. Stop before training.")
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    if not hasattr(swm.data, "load_dataset"):
        raise SystemExit("Installed stable-worldmodel lacks load_dataset; send this output for version alignment.")
    stats = spt.data.dataset_stats.ImageNet
    import numpy as np
    np.testing.assert_allclose(stats["mean"], [0.485, 0.456, 0.406])
    np.testing.assert_allclose(stats["std"], [0.229, 0.224, 0.225])
    with initialize_config_dir(config_dir=str(root / "config" / "train"), version_base=None):
        cfg = compose(config_name="lewm", overrides=["subdir=frequency/preflight"])
    with open_dict(cfg):
        cfg.model._target_ = "frequency_model.FrequencyJEPA"
        cfg.model.frequency_mode = "all"
        cfg.model.cutoff_ratio = 0.25
        cfg.model.frequency_gain = 1.0
        cfg.model.action_encoder.input_dim = 10
    torch.manual_seed(42)
    model = instantiate(cfg.model).cuda().eval()
    assert isinstance(model, FrequencyJEPA)
    pixels = torch.randn(2, 4, 3, 224, 224, device="cuda")
    action = torch.zeros(2, 4, 10, device="cuda")
    with torch.no_grad():
        for mode in ("all", "low", "high"):
            model.frequency_mode = mode
            encoded = model.encode({"pixels": pixels, "action": action})
            predicted = model.predict(encoded["emb"][:, :3], encoded["act_emb"][:, :3])
            assert tuple(predicted.shape) == (2, 3, 192), predicted.shape
            assert torch.isfinite(predicted).all(), mode
            print(mode, "forward passed:", tuple(predicted.shape), flush=True)
    model.frequency_mode = "all"
    loader = swm.wm.utils.load_pretrained
    source = inspect.getsource(loader)
    if ".pt" not in source:
        print("CHECKPOINT API WARNING: installed loader may differ from the inspected .pt API.")
        print("Do not start a full run until checkpoint save/load compatibility is confirmed.")
        raise SystemExit(2)
    if args.with_data:
        path = Path(os.environ["STABLEWM_HOME"]) / "datasets" / "pusht_expert_train.h5"
        data = swm.data.load_dataset(str(path), num_steps=4, frameskip=5,
                                    keys_to_load=["pixels", "action"], keys_to_cache=[])
        sample = data[0]
        print("Dataset sample:", {k: tuple(v.shape) for k, v in sample.items() if hasattr(v, "shape")})
        print("Episodes:", len(data.lengths), "clips:", len(data))
    if args.with_env:
        import gymnasium as gym
        env = gym.make("swm/PushT-v1")
        env.reset(seed=2026)
        print("Installed success definition:\n" + inspect.getsource(type(env.unwrapped).eval_state))
        env.close()
        print("PushT environment reset passed.")
    print("PREFLIGHT PASSED. No training or dataset download was started.")


if __name__ == "__main__":
    main()
