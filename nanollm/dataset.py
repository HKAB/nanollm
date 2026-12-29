"""
Dataset utilities: list parquet files from a data directory.
"""

import os
import json


def list_all_parquet_files(root_dir: str) -> list:
    """Returns a sorted flat list of all .parquet files under root_dir (recursive, no .tmp files)."""
    files = []
    for dirpath, _, filenames in os.walk(root_dir):
        for f in filenames:
            if f.endswith('.parquet') and not f.endswith('.tmp'):
                files.append(os.path.join(dirpath, f))
    return sorted(files)


def get_pretokenize_metadata(dataset_root: str):
    """Returns parsed pretokenize_metadata.json from dataset_root, or None if not found."""
    meta_path = os.path.join(dataset_root, "pretokenize_metadata.json")
    if not os.path.exists(meta_path):
        return None
    with open(meta_path) as f:
        return json.load(f)
