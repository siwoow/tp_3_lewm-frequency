import argparse
from pathlib import Path
import os
import shutil


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    root = Path(os.environ.get("STABLEWM_HOME", str(Path(__file__).resolve().parent.parent / "data"))).expanduser()
    target = root / "datasets" / "pusht_expert_train.h5"
    print("Source: https://huggingface.co/datasets/quentinll/lewm-pusht")
    print("Compressed download: approximately 13.1 GB; decompressed file needs additional space.")
    print("Target:", target)
    if not args.download:
        print("Add --download to fetch and decompress the official dataset.")
        return
    if target.exists():
        with target.open("rb") as f:
            if f.read(8) != b"\x89HDF\r\n\x1a\n":
                raise SystemExit("Existing target is not HDF5; refusing to overwrite it.")
        print("Existing HDF5 found; kept unchanged.")
        return
    from huggingface_hub import hf_hub_download
    import zstandard as zstd
    archive = Path(hf_hub_download(
        repo_id="quentinll/lewm-pusht", repo_type="dataset",
        filename="pusht_expert_train.h5.zst", local_dir=str(root / "downloads"),
    ))
    target.parent.mkdir(parents=True, exist_ok=True)
    with archive.open("rb") as f:
        size = zstd.frame_content_size(f.read(64))
    if size not in (zstd.CONTENTSIZE_UNKNOWN, zstd.CONTENTSIZE_ERROR):
        if shutil.disk_usage(target.parent).free < size + 1024 ** 3:
            raise SystemExit(f"Not enough free space to decompress {size} bytes.")
    partial = target.with_suffix(".h5.partial")
    if partial.exists():
        raise SystemExit(f"Partial output already exists; inspect before retrying: {partial}")
    try:
        with archive.open("rb") as source, partial.open("xb") as dest:
            zstd.ZstdDecompressor().copy_stream(source, dest)
        with partial.open("rb") as f:
            if f.read(8) != b"\x89HDF\r\n\x1a\n":
                raise RuntimeError("Decompressed output does not have an HDF5 signature.")
        partial.rename(target)
    except BaseException:
        print("Incomplete output retained for inspection:", partial)
        raise
    print("Dataset ready:", target)


if __name__ == "__main__":
    main()
