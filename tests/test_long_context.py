import json
import os
import shlex
import subprocess
import tempfile
import unittest
import zipfile
from pathlib import Path

import numpy as np

from nanollm.dataloader import _partition_files, _row_iter
from scripts.long_context import WIDTH, documents, good_window, publish


class LongContextTests(unittest.TestCase):
    def test_boundaries(self):
        chunks = [np.array(a) for a in ([8, 1, 3, 4], [5, 6], [7, 1, 9, 1, 2])]
        self.assertEqual(
            [a.tolist() for a in documents(chunks, 1)], [[3, 4, 5, 6, 7], [9]]
        )
        self.assertFalse(good_window(np.full(WIDTH, 4, dtype=np.int32)))

    def test_real_loader(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "ready"
            rows = np.broadcast_to(
                np.arange(672, dtype=np.int32)[:, None], (672, WIDTH)
            )
            publish(root, rows, [("test", i, 0) for i in range(640)], {}, 20)
            train, val, n = _partition_files(root, 8, 42)
            self.assertEqual((len(train), len(val), n), (8, 8, 1))
            seen = set()
            for p in train:
                it = _row_iter([p], WIDTH)
                for i in range(80):
                    row, (pq, rg, epoch) = next(it)
                    self.assertTrue((row == row[0]).all())
                    self.assertEqual(epoch, 1)
                    seen.add(int(row[0]))
                    if i == 3:
                        it = _row_iter(
                            [p], WIDTH, {"pq_idx": pq, "rg_idx": rg, "epoch": epoch}
                        )
            self.assertEqual(seen, set(range(640)))

    def test_launcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "train"
            data.mkdir()
            (data / "manifest.json").write_text(
                json.dumps(
                    {
                        "steps": 960,
                        "seed": 42,
                        "world_size": 8,
                        "row_length": WIDTH,
                        "train_tokens": 960 * 1048576,
                    }
                )
            )
            for i in range(392):
                (data / f"{i}.parquet").touch()
            env = dict(
                os.environ,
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
            self.assertIn("qwen-ma-2b-long-32k-gc2-v2", cmd(RETRAIN_ID="v2"))
