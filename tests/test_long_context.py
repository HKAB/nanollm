import json
import os
import shlex
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as parquet

from nanollm.dataloader import _partition_files, _row_iter

WIDTH = 32769


class LongContextTests(unittest.TestCase):
    def test_real_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ready"
            root.mkdir()
            for i in range(16):
                rows = np.repeat(np.arange(i * 8, i * 8 + 8, dtype=np.int32), WIDTH)
                blocks = pa.FixedSizeListArray.from_arrays(pa.array(rows), WIDTH)
                parquet.write_table(pa.table({"input_ids": blocks}), root / f"{i}.parquet", row_group_size=4)
            train, val, n = _partition_files(root, 8, 42)
            self.assertEqual((len(train), len(val), n), (8, 8, 1))
            seen = set()
            for p in train:
                it = _row_iter([p], WIDTH)
                for i in range(8):
                    row, (pq, rg, epoch) = next(it)
                    self.assertTrue((row == row[0]).all())
                    self.assertEqual(epoch, 1)
                    seen.add(int(row[0]))
                    if i == 3:
                        it = _row_iter(
                            [p], WIDTH, {"pq_idx": pq, "rg_idx": rg, "epoch": epoch}
                        )
            self.assertEqual(len(seen), 64)

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "train"
            data.mkdir()
            env = dict(
                PATH=os.environ["PATH"],
                DRY_RUN="1",
                DATASET_ROOT=str(data),
                NANOLLM_CACHE_DIR=tmp,
                GEMMA_TOKENIZER_PATH=tmp,
                QWEN_MODEL_PATH=tmp,
                PROBE="0",
            )

            def save(tag, step):
                dest = root / "base_checkpoints" / tag
                dest.mkdir(parents=True)
                cfg = {"num_iterations": 59913, "dataset_root": str(data)}
                (dest / f"meta_{step:06}.json").write_text(
                    json.dumps({"user_config": cfg})
                )
                for name in [f"model_{step:06}"] + [
                    f"optim_{step:06}_rank{i}" for i in range(8)
                ]:
                    with zipfile.ZipFile(dest / f"{name}.pt", "w") as f:
                        f.writestr("data", "test")

            def cmd(**kw):
                launcher = (
                    Path(__file__).resolve().parents[1]
                    / "bash/midtrain/qwen-ma/midtrain_long_ctx.sh"
                )
                out = subprocess.check_output(
                    ["bash", str(launcher)], env={**env, **kw}, text=True
                )
                return shlex.split(out.splitlines()[-1])

            save("qwen-ma-2b-midtrain-b", 58953)
            save("qwen-ma-2b-long-32k", 59000)
            for probe, end in [("1", 58957), ("0", 59913)]:
                args = cmd(PROBE=probe)
                self.assertIn("--stage-from-tag", args)
                self.assertEqual(int(args[args.index("--num-iterations") + 1]), end)
                warmdown = round(float(args[args.index("--warmdown-ratio") + 1]) * end)
                self.assertAlmostEqual(0.05 + 0.95 * (end - 58953) / warmdown, 0.10)
            fresh = cmd(OFFLOAD="1")
            self.assertEqual(fresh[fresh.index("--gradient-checkpointing-interval") + 1], "2")
            self.assertEqual(fresh[fresh.index("--resume-from-step") + 1], "58953")
            self.assertEqual(fresh[fresh.index("--stage-from-tag") + 1], "qwen-ma-2b-midtrain-b")
            self.assertIn("--optimizer-state-offload", fresh)
            save("qwen-ma-2b-long-32k-gc2", 59000)
            with self.assertRaises(subprocess.CalledProcessError):
                cmd()
            self.assertIn("qwen-ma-2b-long-32k-gc2-v2", cmd(MODEL_TAG="qwen-ma-2b-long-32k-gc2-v2"))
