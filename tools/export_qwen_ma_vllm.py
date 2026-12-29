"""Export the native text-only Qwen-MA OPD checkpoint for vLLM 0.25."""

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import AutoTokenizer, Qwen3_5ForCausalLM, Qwen3_5TextConfig

TEMPLATE = """{%- if tools -%}{{ raise_exception('This endpoint supports text chat only.') }}{%- endif -%}
{{- bos_token -}}
{%- for m in messages -%}
{%- if m.role not in ['system','user','assistant'] or m.content is not string or m.tool_calls -%}
{{- raise_exception('Expected plain system/user/assistant text.') -}}
{%- endif -%}
{{- '<|turn>' + ('model' if m.role == 'assistant' else m.role) + '\\n' + m.content + '<turn|>\\n' -}}
{%- endfor -%}
{%- if add_generation_prompt -%}{{- '<|turn>model\\n' -}}{%- endif -%}
"""


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def export(checkpoint, step, base, out):
    meta = json.loads((checkpoint / f"meta_{step:06}.json").read_text())
    cfg = meta["model_config"]
    if cfg["architectures"] != ["QwenMaForCausalLM"] or cfg.get("gemma_embedding_dim") is not None:
        raise ValueError("Expected a Qwen-MA checkpoint without scaled/projected embeddings")
    config = json.loads((base / "config.json").read_text())
    text = config["text_config"]
    fields = dict(
        hidden_size="emb_dim",
        intermediate_size="hidden_dim",
        num_hidden_layers="n_layers",
        num_attention_heads="n_heads",
        num_key_value_heads="n_kv_groups",
        max_position_embeddings="context_length",
    )
    for field in (
        "rms_norm_eps",
        "head_dim",
        "hidden_act",
        "layer_types",
        "linear_num_key_heads",
        "linear_num_value_heads",
        "linear_key_head_dim",
        "linear_value_head_dim",
        "linear_conv_kernel_dim",
    ):
        fields[field] = field
    for dest, src in fields.items():
        if text[dest] != cfg[src]:
            raise ValueError(f"Incompatible base config: {dest}")
    rope = text["rope_parameters"]
    if (
        rope["rope_theta"] != cfg["rope_base"]
        or rope["partial_rotary_factor"] != cfg["partial_rotary_factor"]
    ):
        raise ValueError("Incompatible rotary settings")
    tokfile = checkpoint / "tokenizer/tokenizer.json"
    tok = Tokenizer.from_file(str(tokfile))
    if tok.get_vocab_size() != cfg["vocab_size"]:
        raise ValueError("Tokenizer size mismatch")
    special = dict(bos_token="<bos>", eos_token="<turn|>", pad_token="<pad>", unk_token="<unk>")
    ids = {k + "_id": tok.token_to_id(v) for k, v in special.items()}
    ids.pop("unk_token_id")
    ids["eos_token_id"] = [tok.token_to_id("<turn|>"), tok.token_to_id("<eos>")]
    if ids != {"bos_token_id": 2, "pad_token_id": 0, "eos_token_id": [106, 1]}:
        raise ValueError("Unexpected tokenizer special IDs")
    # This vLLM registry uses the multimodal wrapper even for --language-model-only.
    config.update(
        architectures=["Qwen3_5ForConditionalGeneration"],
        tie_word_embeddings=False,
        dtype="bfloat16",
        image_token_id=258880,
        video_token_id=258884,
        vision_start_token_id=255999,
        vision_end_token_id=258882,
        **ids,
    )
    text.update(vocab_size=cfg["vocab_size"], tie_word_embeddings=False, mtp_num_hidden_layers=0, **ids)
    state = torch.load(checkpoint / f"model_{step:06}.pt", map_location="cpu", weights_only=True, mmap=True)
    renamed = {}
    for k, v in state.items():
        name = (
            k.removeprefix("_orig_mod.")
            .replace("transformer.h.", "model.layers.")
            .replace("transformer.wte.", "model.embed_tokens.")
            .replace("final_norm.", "model.norm.")
        )
        if name in renamed:
            raise ValueError(name)
        renamed[name] = v
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**text))
    model.load_state_dict(renamed, strict=True, assign=True)
    if torch.equal(renamed["lm_head.weight"], renamed["model.embed_tokens.weight"]):
        raise ValueError("Expected an independent LM head")
    out.mkdir(parents=True, exist_ok=False)
    for name in ("preprocessor_config.json", "video_preprocessor_config.json"):
        shutil.copyfile(base / name, out / name)
    shutil.copyfile(tokfile, out / "tokenizer.json")
    dump(out / "config.json", config)
    dump(out / "generation_config.json", ids)
    dump(
        out / "tokenizer_config.json",
        dict(
            tokenizer_class="PreTrainedTokenizerFast",
            model_max_length=cfg["context_length"],
            add_bos_token=False,
            add_eos_token=False,
            clean_up_tokenization_spaces=False,
            **special,
        ),
    )
    (out / "chat_template.jinja").write_text(TEMPLATE)
    tokenizer = AutoTokenizer.from_pretrained(out, local_files_only=True)
    if tok.get_vocab() != tokenizer.get_vocab():
        raise ValueError("Tokenizer IDs changed")
    from nanollm.opd.vllm import student_prompt
    from nanollm.tokenizers.gemma4_tokenizer import Gemma4Tokenizer

    for turns in [
        [("user", "Xin chào!")],
        [("system", "Be brief."), ("user", "Hello"), ("assistant", "Hi"), ("user", "2+2?")],
    ]:
        msgs = [{"role": r, "content": s} for r, s in turns]
        actual = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        if tokenizer.encode(actual) != student_prompt(Gemma4Tokenizer(tok), msgs):
            raise ValueError("Chat template does not match OPD")
    print(
        f"Validated {len(renamed)} tensors, {sum(v.numel() for v in renamed.values()):,} parameters and chat template",
        flush=True,
    )
    weights = {
        k.replace("model.", "model.language_model.", 1)
        if k.startswith("model.")
        else k: v.bfloat16().contiguous()
        for k, v in renamed.items()
    }
    save_file(weights, out / "model.safetensors", metadata={"format": "pt"})
    print(out, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("base", type=Path, help="Local Qwen3.5-2B config directory")
    parser.add_argument("out", type=Path)
    parser.add_argument("--step", type=int, required=True)
    args = parser.parse_args()
    export(args.checkpoint, args.step, args.base, args.out)
