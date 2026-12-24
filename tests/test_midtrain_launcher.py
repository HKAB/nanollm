import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest
import zipfile


class MidtrainLauncherTest(unittest.TestCase):
    def test_stage_restart_and_completion(self):
        launcher = Path(__file__).resolve().parents[1] / "bash/midtrain/qwen-ma/midtrain.sh"
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = root / "train"
            data.mkdir()
            (data / "manifest.json").write_text(json.dumps({
                "world_size": 8, "seed": 42, "train_tokens": 7536640000,
            }))
            for i in range(408):
                (data / f"{i}.parquet").touch()
            env = dict(os.environ, DRY_RUN="1", NANOLLM_CACHE_DIR=tmp, DATASET_ROOT=str(data),
                       QWEN_MODEL_PATH=tmp, GEMMA_TOKENIZER_PATH=tmp)

            def save(tag, step, ranks=8):
                dest = root / "base_checkpoints" / tag
                dest.mkdir(parents=True, exist_ok=True)
                config = {"dataset_root": str(data)}
                (dest / f"meta_{step:06}.json").write_text(json.dumps({"user_config": config}))
                for name in [f"model_{step:06}"] + [f"optim_{step:06}_rank{i}" for i in range(ranks)]:
                    with zipfile.ZipFile(dest / f"{name}.pt", "w") as f:
                        f.writestr("data", "stub")

            def run():
                result = subprocess.check_output(["bash", str(launcher)], env=env, text=True)
                return shlex.split(result.splitlines()[-1])

            save("qwen-ma-2b", 51800)
            first = run()
            self.assertIn("--stage-from-tag", first)
            self.assertEqual(first[first.index("--resume-from-step")+1], "51800")
            self.assertEqual(first[first.index("--num-iterations")+1], "58953")
            tag = first[first.index("--model-tag")+1]
            self.assertNotEqual(tag, "qwen-ma-2b")
            save(tag, 51900)
            save(tag, 52000, ranks=7)
            resumed = run()
            self.assertNotIn("--stage-from-tag", resumed)
            self.assertEqual(resumed[resumed.index("--resume-from-step")+1], "51900")
            save(tag, 58953)
            self.assertNotIn("torchrun", run())
