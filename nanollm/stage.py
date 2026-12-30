"""Select a complete model and optimizer checkpoint before launching a training stage."""

import argparse
import json
import os
import zipfile
from pathlib import Path


def complete(folder, step, ranks):
    if not (folder / f"meta_{step:06}.json").is_file():
        return False
    return zipfile.is_zipfile(folder / f"model_{step:06}.pt") and all(
        zipfile.is_zipfile(folder / f"optim_{step:06}_rank{i}.pt") for i in range(ranks)
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("start", type=int)
    parser.add_argument("ranks", type=int)
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()
    base = Path(os.environ["NANOLLM_CACHE_DIR"]) / "base_checkpoints"
    source, output = base / args.source, base / args.output
    if source.resolve() == output.resolve():
        parser.error("Choose a different MODEL_TAG to protect the source checkpoint")
    if output.exists() and any(output.iterdir()):
        if args.fresh:
            parser.error("Output already in use. Set MODEL_TAG to a new tag")
        for meta in sorted(output.glob("meta_*.json"), reverse=True):
            step = int(meta.stem.split("_")[1])
            if not complete(output, step, args.ranks):
                continue
            config = json.loads(meta.read_text())["user_config"]
            if Path(config["dataset_root"]).resolve() != Path(os.environ["DATASET_ROOT"]).resolve():
                parser.error("Checkpoint belongs to a different dataset")
            print(step)
            return
        parser.error("No complete checkpoint in output directory. Choose a new MODEL_TAG")
    if not complete(source, args.start, args.ranks):
        parser.error(f"Incomplete checkpoint in {source} at step {args.start}")
    if not args.fresh:
        print(args.start)


if __name__ == "__main__":
    main()
