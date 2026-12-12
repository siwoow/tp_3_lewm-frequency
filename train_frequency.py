import os
import sys


def main():
    seed = 42
    for value in sys.argv[1:]:
        if value.startswith("seed="):
            seed = int(value.split("=", 1)[1])
    os.environ.setdefault("PYTHONHASHSEED", str(seed))
    import lightning as pl
    pl.seed_everything(seed, workers=True)
    from train import run
    sys.argv[1:1] = ["--config-path", os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "train")]
    run()


if __name__ == "__main__":
    main()
