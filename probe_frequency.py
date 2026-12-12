import argparse
import json
import os
from pathlib import Path


def sample_rows(rng, episode_ids, lengths, offsets, count):
    import numpy as np
    available = int(np.sum(lengths[episode_ids]))
    if count > available:
        raise ValueError("More probe frames requested than available")
    chosen = set()
    while len(chosen) < count:
        ep = int(rng.choice(episode_ids))
        chosen.add(int(offsets[ep] + rng.integers(int(lengths[ep]))))
    return np.asarray(sorted(chosen), dtype=np.int64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--train-frames", type=int, default=5000)
    parser.add_argument("--test-frames", type=int, default=1000)
    parser.add_argument("--split-seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()
    import h5py
    import hdf5plugin
    import numpy as np
    import torch
    import stable_worldmodel as swm
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from utils import get_img_preprocessor

    root = Path(os.environ.get("STABLEWM_HOME", str(Path(__file__).resolve().parent.parent / "data"))).expanduser()
    data_path = root / "datasets" / "pusht_expert_train.h5"
    model = swm.wm.utils.load_pretrained(args.checkpoint).cuda().eval()
    model.requires_grad_(False)
    transform = get_img_preprocessor(source="pixels", target="pixels", img_size=224)
    with h5py.File(data_path, "r") as f:
        lengths = f["ep_len"][:]
        offsets = f["ep_offset"][:]
        if len(lengths) < 2 or f["state"].shape[-1] not in (5, 7):
            raise ValueError("Expected standard PushT state [agent_x, agent_y, block_x, block_y, theta]")
        rng = np.random.default_rng(args.split_seed)
        episodes = rng.permutation(len(lengths))
        cut = max(1, min(len(episodes) - 1, int(0.9 * len(episodes))))
        train_rows = sample_rows(rng, episodes[:cut], lengths, offsets, args.train_frames)
        test_rows = sample_rows(rng, episodes[cut:], lengths, offsets, args.test_frames)
        assert not np.intersect1d(train_rows, test_rows).size

        def extract(rows):
            features = []
            states = []
            for start in range(0, len(rows), args.batch_size):
                index = rows[start:start + args.batch_size]
                pixels = torch.from_numpy(f["pixels"][index])
                if pixels.shape[-1] == 3:
                    pixels = pixels.permute(0, 3, 1, 2)
                pixels = transform({"pixels": pixels})["pixels"].unsqueeze(1).cuda()
                with torch.no_grad():
                    z = model.encode({"pixels": pixels})["emb"][:, 0]
                features.append(z.cpu().float().numpy())
                states.append(f["state"][index][:, :5])
            return np.concatenate(features), np.concatenate(states)

        train_z, train_state = extract(train_rows)
        test_z, test_state = extract(test_rows)
    def targets(state):
        return np.column_stack([state[:, :4], np.cos(state[:, 4]), np.sin(state[:, 4])])
    scaler = StandardScaler().fit(train_z)
    probe = Ridge(alpha=1.0).fit(scaler.transform(train_z), targets(train_state))
    pred = probe.predict(scaler.transform(test_z))
    angle = np.arctan2(pred[:, 5], pred[:, 4])
    angle_error = np.arctan2(np.sin(angle - test_state[:, 4]), np.cos(angle - test_state[:, 4]))
    result = {
        "checkpoint": args.checkpoint, "split_seed": args.split_seed,
        "train_frames": len(train_rows), "test_frames": len(test_rows),
        "agent_position_rmse_px": float(np.sqrt(np.mean(np.sum((pred[:, :2] - test_state[:, :2]) ** 2, axis=1)))),
        "block_position_rmse_px": float(np.sqrt(np.mean(np.sum((pred[:, 2:4] - test_state[:, 2:4]) ** 2, axis=1)))),
        "block_angle_mae_deg": float(np.mean(np.abs(angle_error)) * 180 / np.pi),
        "mean_latent_std": float(train_z.std(axis=0).mean()),
        "protocol": "Probe labels split by episode; world-model training retains upstream clip split.",
    }
    out = root / "frequency_probes" / Path(args.checkpoint).parent.name
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "probe_rows.npz", train_rows=train_rows, test_rows=test_rows,
                        dataset_shape=np.array([len(lengths), int(lengths.sum())]))
    (out / "results.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
