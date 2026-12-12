import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def make_run_id(mode, cutoff, seed, gain):
    cut = f"{cutoff:g}".replace(".", "p")
    factor = f"{gain:g}".replace(".", "p")
    return f"{mode}_c{cut}_g{factor}_s{seed}"


def train_command(args, run_id):
    return [
        sys.executable, "train_frequency.py", "data=pusht",
        f"data.dataset.name={args.dataset}",
        "model._target_=frequency_model.FrequencyJEPA",
        f"+model.frequency_mode={args.mode}",
        f"+model.cutoff_ratio={args.cutoff}",
        f"+model.frequency_gain={args.gain}",
        f"seed={args.seed}", "trainer.devices=1", "trainer.accelerator=gpu",
        f"trainer.max_epochs={1 if args.smoke else 10}", "trainer.precision=bf16-mixed",
        "img_size=224", "embed_dim=192", "history_size=3", "num_preds=1",
        "data.dataset.frameskip=5", f"loader.batch_size={args.batch_size}",
        "loss.sigreg.weight=0.1", "loss.sigreg.kwargs.num_proj=1024",
        "optimizer.lr=5e-5", "optimizer.weight_decay=0.001",
        "wandb.enabled=false", f"subdir=frequency/{run_id}",
        f"output_model_name=frequency/{run_id}",
        *(["+trainer.limit_train_batches=2", "+trainer.limit_val_batches=1"] if args.smoke else []),
        *args.overrides,
    ]


def eval_command(args, run_id):
    return [
        sys.executable, "eval.py", "--config-name=pusht",
        f"policy=frequency/{run_id}/weights_epoch_10.pt",
        f"seed={args.eval_seed}", "eval.num_eval=50", "eval.eval_budget=50",
        "eval.goal_offset_steps=25", "plan_config.horizon=5",
        "plan_config.receding_horizon=5", "plan_config.action_block=5",
        "solver.num_samples=300", "solver.n_steps=30", "solver.topk=30",
        "solver.var_scale=1.0", f"output.filename=results_eval{args.eval_seed}.txt",
        *args.overrides,
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["train", "eval"])
    parser.add_argument("--mode", choices=["all", "low", "high"], default="all")
    parser.add_argument("--cutoff", type=float, default=0.25)
    parser.add_argument("--gain", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--eval-seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--dataset", default="pusht_expert_train.h5")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("overrides", nargs="*")
    args = parser.parse_intermixed_args()
    if args.smoke and args.stage != "train":
        parser.error("--smoke is only for a short training check")
    from frequency_filter import validate
    validate(args.mode, args.cutoff, args.gain)
    run_id = make_run_id(args.mode, args.cutoff, args.seed, args.gain)
    if args.smoke:
        run_id += "_smoke"
    command = train_command(args, run_id) if args.stage == "train" else eval_command(args, run_id)
    print(shlex.join(command), flush=True)
    if not args.execute:
        print("DRY RUN: add --execute to run this command.")
        return
    root = Path(__file__).resolve().parent
    if not (root / "jepa.py").exists():
        raise SystemExit("Copy this package's Python files into your existing le-wm repository first.")
    env = os.environ.copy()
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env["PYTHONHASHSEED"] = str(args.seed)
    env.setdefault("STABLEWM_HOME", str(root.parent / "data"))
    env.setdefault("SDL_VIDEODRIVER", "dummy")
    env.setdefault("MUJOCO_GL", "egl")
    store = Path(env["STABLEWM_HOME"]).expanduser().resolve()
    checkpoint_dir = store / "checkpoints" / "frequency" / run_id
    if args.stage == "train" and checkpoint_dir.exists() and any(checkpoint_dir.iterdir()):
        raise SystemExit(f"Run already exists; refusing to overwrite: {checkpoint_dir}")
    if args.stage == "eval" and not (checkpoint_dir / "weights_epoch_10.pt").exists():
        raise SystemExit(f"Missing final checkpoint: {checkpoint_dir / 'weights_epoch_10.pt'}")
    if args.stage == "train":
        candidate = Path(args.dataset).expanduser()
        if not candidate.is_absolute():
            candidate = store / "datasets" / candidate
        if not candidate.exists():
            raise SystemExit(f"Missing dataset: {candidate}. Run download_data.py first.")
    logs = store / "frequency_logs" / run_id
    logs.mkdir(parents=True, exist_ok=True)
    receipt = {"command": command, "run_id": run_id, "stage": args.stage,
               "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                 for p in root.glob("*.py")},
               "environment": {k: env[k] for k in ("STABLEWM_HOME", "PYTHONHASHSEED")}}
    (logs / f"{args.stage}_command.json").write_text(json.dumps(receipt, indent=2))
    if args.stage == "train":
        freeze = subprocess.run([sys.executable, "-m", "pip", "freeze"], env=env,
                                capture_output=True, text=True, check=True)
        (logs / "requirements-lock.txt").write_text(freeze.stdout)
    with (logs / f"{args.stage}.log").open("a", buffering=1) as log:
        with subprocess.Popen(command, cwd=root, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
            status = process.wait()
    if status:
        raise SystemExit(status)


if __name__ == "__main__":
    main()
