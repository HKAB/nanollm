"""Vietnamese IFBench prompts and deterministic instruction-following rewards."""

import json
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def _loose_variants(text):
    lines = text.split("\n")
    for part in (lines, lines[1:], lines[:-1], lines[1:-1]):
        value = text if part is lines else "\n".join(part).strip()
        if part is not lines:
            yield value
        yield value.replace("*", "")


class IFBench:
    def __init__(self, root, split, *, shaped=False):
        try:
            from ifbench.instructions_registry import INSTRUCTION_DICT
        except ImportError as exc:
            raise ImportError("Install the Vietnamese IFBench checkers and dependencies as described in bash/README.md") from exc

        self.registry = INSTRUCTION_DICT
        self.shaped = shaped
        self.rows = []
        path = Path(root) / f"{split}.jsonl"
        with path.open(encoding="utf-8") as stream:
            for line_no, line in enumerate(stream, 1):
                row = json.loads(line)
                ids, kwargs = row["instruction_id_list"], row["kwargs"]
                if not ids or len(ids) != len(kwargs) or not row["prompt"].strip():
                    raise ValueError(f"{path}:{line_no}: invalid prompt or instruction metadata")
                unknown = set(ids) - self.registry.keys()
                if unknown:
                    raise ValueError(f"{path}:{line_no}: unknown IFBench instructions {unknown}")
                self.rows.append((row["prompt"], ids, kwargs))
        if not self.rows:
            raise ValueError(f"Empty IFBench split: {path}")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        prompt, ids, kwargs = self.rows[index]
        return {
            "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": ""}],
            "instruction_id_list": ids,
            "kwargs": kwargs,
        }

    def score(self, row, text, *, shaped=False):
        if not text.strip():
            return 0.0
        ids = row["instruction_id_list"]
        total = 0.0
        for name, kwargs in zip(ids, row["kwargs"], strict=True):
            checker = self.registry[name](name)
            checker.build_description(**{k: v for k, v in (kwargs or {}).items() if v is not None})
            if "prompt" in (checker.get_instruction_args() or {}):
                checker.build_description(prompt=row["messages"][0]["content"])

            def follows(candidate):
                try:
                    return bool(candidate.strip()) and checker.check_following(candidate)
                except Exception:
                    logger.exception("IFBench checker %s rejected a malformed completion", name)
                    return False

            if follows(text):
                total += 1.0
            elif shaped and any(follows(candidate) for candidate in _loose_variants(text)):
                total += 0.15
        return total / len(ids)

    def group_rewards(self, row, texts):
        return [self.score(row, text, shaped=self.shaped) for text in texts]

    def evaluate(self, row, text):
        return self.score(row, text) == 1.0
