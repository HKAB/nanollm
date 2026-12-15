"""Prefix-slice the original Inkling 2 Mini text checkpoint into an Inkling MoE."""

import json
from contextlib import ExitStack
from pathlib import Path

import torch
from safetensors import safe_open

from nanollm.models.inkling import InklingConfig


def inkling_mini_student_config(overrides):
    return InklingConfig(**{
        "n_layers": 24, "block_size": 6, "core_start": 6, "core_end": 18,
        "n_heads": 9, "n_kv_groups": 3, "num_experts": 128,
        "num_experts_per_tok": 8, "moe_intermediate_size": 256,
        **overrides,
    })


def _validate(cfg, teacher):
    loop = teacher["loop_config"]
    exact = {
        "n_layers": teacher["num_hidden_layers"],
        "block_size": teacher["n_layers_per_attn_res_block"],
        "core_start": loop["core_start"], "core_end": loop["core_end"],
        "num_passes": loop["num_passes"], "head_dim": teacher["head_dim"],
        "vocab_size": teacher["unpadded_vocab_size"],
        "conv_kernel_size": teacher["sconv_kernel_size"], "d_rel": teacher["d_rel"],
        "num_experts": teacher["n_routed_experts"],
    }
    for name, value in exact.items():
        if getattr(cfg, name) != value:
            raise ValueError(f"Inkling teacher initialization requires {name}={value}")
    max_values = {
        "emb_dim": teacher["hidden_size"], "n_heads": teacher["num_attention_heads"],
        "n_kv_groups": teacher["num_key_value_heads"],
        "moe_intermediate_size": teacher["intermediate_size"], "loop_gate_rank": loop["gate_rank"],
        "sliding_window": teacher["sliding_window_size"], "rel_extent": teacher["rel_extent"],
    }
    for name, value in max_values.items():
        if getattr(cfg, name) > value:
            raise ValueError(f"Inkling student {name} exceeds the teacher's {value}")
    if cfg.n_heads * teacher["num_key_value_heads"] != cfg.n_kv_groups * teacher["num_attention_heads"]:
        raise ValueError("Inkling teacher initialization requires retaining complete GQA groups")


def _decode_experts(read, key, experts, rows, width):
    source = read(key)
    dtype = source.get_dtype()
    if dtype == "U8":
        block = 16
        blocks = (width + block - 1) // block
        packed = source[experts, :rows, :blocks * 8]
        indices = torch.stack((packed & 15, packed >> 4), dim=-1).flatten(-2)
        table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, 0, -.5, -1, -1.5, -2, -3, -4, -6])
        values = table[indices.long()]
        scales = read(key + "_scale")[experts, :rows, :blocks].float()
        outer = read(key + "_amax")[experts].float() / read(key + "_outer_scale_denominator")[:].float()
        scales = scales * outer.reshape(-1, 1, 1)
    elif dtype == "F8_E4M3":
        block = 32
        blocks = (width + block - 1) // block
        values = source[experts, :rows, :blocks * block].float()
        exponents = read(key + "_scale")[experts, :rows, :blocks].int() - 127
        scales = torch.ldexp(torch.ones_like(exponents, dtype=torch.float32), exponents)
    else:
        raise ValueError(f"Unexpected {dtype} expert format for {key}")
    return (values.unflatten(-1, (-1, block)) * scales.unsqueeze(-1)).flatten(-2)[..., :width]


@torch.no_grad()
def _transfer(model, read, teacher):
    cfg = model.config
    teacher_width = teacher["hidden_size"]
    width = cfg.emb_dim
    rank = cfg.loop_gate_rank

    def crop(target, name):
        source = read(name)
        if source.get_shape() != list(target.shape):
            return source[tuple(slice(size) for size in target.shape)]
        return source[:]

    def copy(target, name):
        source = crop(target, name)
        if source.shape != target.shape:
            raise ValueError(f"Inkling tensor {name} has slice {source.shape}, expected {target.shape}")
        target.copy_(source)

    def copy_query(target, name):
        source = read(name)[:].reshape(-1, teacher_width)
        if source.shape[0] != target.shape[0]:
            raise ValueError(f"Unexpected query count for {name}")
        target.copy_(source[:, :width])

    copy(model.transformer.wte.weight, "embed.weight")
    copy(model.lm_head.weight, "unembed.weight")
    copy(model.transformer.h[0].embedding_norm.weight, "embed_norm.weight")
    copy(model.final_norm.weight, "norm.weight")
    copy_query(model.final_norm.residual_query, "attn_res.output_query")
    q_messages = read("middle_cycle_cross_pass_queries")[:]
    kv_messages = read("middle_cycle_cross_pass_kv_queries")[:]

    for idx, layer in enumerate(model.transformer.h):
        prefix = f"layers.{idx}."
        attn = layer.attn
        for target, key in (
            (attn.q_proj.weight, "wq_du.weight"), (attn.k_proj.weight, "wk_dv.weight"),
            (attn.v_proj.weight, "wv_dv.weight"), (attn.o_proj.weight, "wo_ud.weight"),
            (attn.output_gate.weight, "gate_attn.weight"), (attn.sink_proj.weight, "attn_sink_proj.weight"),
            (attn.rel_proj.weight, "wr_du.weight"), (attn.rel_basis, "rel_logits_proj.proj"),
            (attn.q_scale, "q_l2_clip.scale"), (attn.rel_scale, "rel_l2_clip.scale"),
        ):
            copy(target, prefix + "attn." + key)
        for conv, name in ((layer.attn_conv, "attn_sconv"), (layer.mlp_conv, "mlp_sconv"),
                           (attn.k_conv, "attn.k_sconv"), (attn.v_conv, "attn.v_sconv")):
            key = prefix + name
            if conv.dynamic is None:
                value = read(key + ".weight")[:conv.weight.shape[0]].reshape_as(conv.weight)
            else:
                value = read(key + ".static_w")[:, :conv.weight.shape[0]].T
                copy(conv.dynamic.weight, key + ".weight_proj")
            conv.weight.copy_(value)
        norms = ("attn_norm",) if layer.local else ("q_input_norm", "k_input_norm", "v_input_norm")
        for norm, name in zip(layer.attn_norms, norms):
            copy(norm.weight, prefix + name + ".weight")
        copy(layer.mlp_norm.weight, prefix + "mlp_norm.weight")
        if layer.attention_query is not None:
            copy_query(layer.attention_query, f"attn_res.attn_queries.{idx - 1}")
        copy_query(layer.mlp_query, f"attn_res.mlp_queries.{idx}")

        if cfg.core_start <= idx < cfg.core_end:
            offset = 2 * (idx - cfg.core_start)
            layer.message_queries.copy_(torch.stack((
                q_messages[offset], kv_messages[offset], kv_messages[offset + 1], q_messages[offset + 1],
            ))[:, :width])
            for gate, controller in zip(layer.message_gates, ("attn", "k", "v", "mlp")):
                key = prefix + f"controllers.{controller}."
                down = read(key + "down_weight")[:]
                if down.shape[0] == 2 * teacher_width:
                    down = down.T
                # The two input halves correspond to the residual and the previous-pass message.
                gate.down.weight.copy_(torch.cat((down[:rank, :width], down[:rank, teacher_width:teacher_width + width]), -1))
                for target, name in ((gate.forget.weight, "forget_weight"), (gate.message.weight, "gain_weight")):
                    value = read(key + name)[:]
                    if value.shape[0] != teacher_width:
                        value = value.T
                    target.copy_(value[:width, :rank])

        mlp = layer.mlp
        copy(mlp.gate.weight, prefix + "mlp.gate.weight")
        copy(mlp.expert_bias, prefix + "mlp.gate.bias")
        expert_width = cfg.moe_intermediate_size
        for start in range(0, cfg.num_experts, 8):
            experts = slice(start, min(start + 8, cfg.num_experts))
            key = prefix + "mlp.experts."
            gate_up = _decode_experts(read, key + "w13_weight", experts, 2 * expert_width, width)
            mlp.gate_up_proj[experts].copy_(torch.cat((gate_up[:, 0::2], gate_up[:, 1::2]), dim=1))
            mlp.down_proj[experts].copy_(_decode_experts(read, key + "w2_weight", experts, width, expert_width))


def initialize_from_inkling_mini(model, snapshot):
    path = Path(snapshot)
    teacher = json.loads((path / "config.json").read_text())["text_config"]
    _validate(model.config, teacher)
    index = path / "model.safetensors.index.json"
    if not index.is_file():
        with safe_open(path / "model.safetensors", framework="pt", device="cpu") as shard:
            _transfer(model, lambda name: shard.get_slice("model.llm." + name), teacher)
        return
    files = json.loads(index.read_text())["weight_map"]
    with ExitStack() as stack:
        shards = {}

        def read(name):
            name = "model.llm." + name
            if name not in files:
                raise ValueError(f"Inkling 2 Mini checkpoint is missing {name}")
            filename = files[name]
            if filename not in shards:
                shards[filename] = stack.enter_context(safe_open(path / filename, framework="pt", device="cpu"))
            return shards[filename].get_slice(name)

        _transfer(model, read, teacher)
