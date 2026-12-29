"""Vietnamese IFBench prompts and deterministic instruction-following rewards."""

import json
import logging
import re
from pathlib import Path

logger = logging.getLogger(__name__)


def _loose_variants(text):
    lines = text.split("\n")
    for part in (lines, lines[1:], lines[:-1], lines[1:-1]):
        value = text if part is lines else "\n".join(part).strip()
        if part is not lines:
            yield value
        yield value.replace("*", "")


def _style(text):
    """Prefer no leading Dạ, fewer bullets, then fewer line breaks."""
    plain = text.lstrip(" \t\r\n*_>`-+•‣▪◦\"'“”‘’([{")
    return (
        bool(re.match(r"dạ\b", plain.casefold())),
        len(re.findall(r"(?m)^\s*(?:[-+*•‣▪◦]|(?:\d+|[A-Za-z])[.)])\s+", text)),
        len(re.findall(r"\r\n?|\n", text)),
    )


def break_ties(scores, texts, weight):
    """Rank equal positive scores within one prompt without crossing score levels."""
    result = scores.copy()
    previous = 0.0
    for score in sorted(set(scores)):
        indices = [i for i, value in enumerate(scores) if value == score]
        if score > 0 and len(indices) > 1:
            keys = {i: _style(texts[i]) for i in indices}
            order = sorted(set(keys.values()))
            if len(order) > 1:
                penalty = min(weight, (score - previous) / 2) / (len(order) - 1)
                for i, key in keys.items():
                    result[i] -= penalty * order.index(key)
        previous = score
    return result


class IFBench:
    def __init__(self, root, split, *, shaped=False, style_weight=1e-4):
        try:
            from ifbench.instructions_registry import INSTRUCTION_DICT
        except ImportError as exc:
            raise ImportError("Install the Vietnamese IFBench checkers and dependencies as described in bash/README.md") from exc

        self.registry = INSTRUCTION_DICT
        self.shaped = shaped
        self.style_weight = style_weight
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
        scores = [self.score(row, text, shaped=self.shaped) for text in texts]
        return break_ties(scores, texts, self.style_weight) if self.style_weight else scores

    def evaluate(self, row, text):
        return self.score(row, text) == 1.0
