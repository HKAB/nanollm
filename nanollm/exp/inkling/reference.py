"""Compare the native Base decoder with Transformers on a saved validation prefix."""

import argparse
import json
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file


def compare(native, reference, labels):
    # The released LM head may include padding rows beyond the tokenizer vocabulary.
    if native.shape[:-1] != reference.shape[:-1] or reference.size(-1) < native.size(-1):
        raise ValueError(f"Incompatible logits {native.shape} and {reference.shape}")
    reference = reference[..., :native.size(-1)].float()
    native = native.float()
    metrics = {
        "tokens": labels.numel(),
        "native_ppl": math.exp(F.cross_entropy(native.flatten(0, 1), labels.flatten()).item()),
        "transformers_ppl": math.exp(F.cross_entropy(reference.flatten(0, 1), labels.flatten()).item()),
        "top1_agreement": (native.argmax(-1) == reference.argmax(-1)).float().mean().item(),
        "kl_transformers_to_native_nats": F.kl_div(
            native.log_softmax(-1), reference.log_softmax(-1), log_target=True, reduction="sum"
        ).item() / labels.numel(),
    }
    if not all(math.isfinite(value) for value in metrics.values()):
        raise ValueError("Non-finite reference comparison")
    return metrics


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    directory = parser.parse_args().output
    snapshot = json.loads((directory / "settings.json").read_text())["snapshot"]
    probe = load_file(directory / "probe.safetensors")
    try:
        from transformers import AutoModelForMultimodalLM
    except ImportError as error:
        raise SystemExit("Use a separate Transformers environment with inkling2_loop and "
                         "AutoModelForMultimodalLM support. See the experiment README.") from error

    model = AutoModelForMultimodalLM.from_pretrained(
        snapshot, local_files_only=True, device_map="auto", dtype=torch.bfloat16
    ).eval()
    logits = model(input_ids=probe["x"].to(model.device), use_cache=False).logits
    metrics = compare(probe["logits"], logits.cpu(), probe["y"])
    result = json.dumps(metrics, indent=2)
    (directory / "reference.json").write_text(result + "\n")
    print(result)


if __name__ == "__main__":
    main()
