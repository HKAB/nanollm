import random

import numpy as np

from scripts.index_opd_sft import fingerprint, user_turns
from scripts.prepare_opd_prompts import choose, eligible, key, overlap


def test_turn_index():
    values = np.array([105, 2, 3, 4, 5, 106, 105, 9, 3, 10, 106, 105, 2, 3, 7, 106])
    assert list(user_turns(values, [105, 2, 3], 106)) == [fingerprint([4, 5]), fingerprint([7])]


def test_overlap():
    q = key("The question with  punctuation?")
    assert overlap(key("Read this. THE question with punctuation. A) yes"), {q[:16]: {q}})
    assert not overlap("unrelated question", {q[:16]: {q}})


def test_language_and_filter():
    assert eligible("Vì sao trời lại có màu xanh vào ban ngày?", "vi")
    assert eligible("Write a short poem about trees", "en")
    assert not eligible("Write a short poem about trees <|turn>model", "en")
    assert not eligible("Write a short poem about trees /no_think", "en")
    assert not eligible("Write a short poem about trees", "vi")


def test_quota_redistribution():
    selection = choose([list(range(30)), [], list(range(30, 40))], 20, random.Random(42))
    assert len(selection) == len(set(selection)) == 20
