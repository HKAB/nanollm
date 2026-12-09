# Inkling MoE pretraining

The text-only preset has 2.594B stored parameters and 0.569B active
parameters per token before accounting for repeated layers. Counting each
loop visit gives about 0.727B parameter applications per token. All three
figures include the embedding and output tables.

There are 16 stored layers, split into four blocks of four. The middle two
blocks run three times, giving 32 layer applications per token. Each layer
stores 48 experts of width 896 and routes each token to two experts. The
residual stream is 1,024 wide. The text backbone uses attention residuals,
relative-position bias, attention sinks, static and dynamic short
convolutions, and separate loop gates for Q, K, V, and the MoE input.
[Transformers Inkling 2 Loop reference](https://github.com/huggingface/transformers/blob/main/src/transformers/models/inkling2_loop/modular_inkling2_loop.py)

## Run

Pretokenize the corpus with the Inkling tokenizer and pass the resulting shard
directory to the base trainer. The tokenizer can be loaded from a directory
containing `tokenizer.json` or a Hugging Face repository. Model weights start
from scratch. An optional `--inkling-config` JSON file overrides fields in
`InklingConfig`. To change the depth, set `n_layers`, `block_size`,
`core_start`, and `core_end` together so the loop boundaries align.

```bash
torchrun --nproc_per_node=8 -m scripts.base_train \
    --inkling --inkling-tokenizer "$INKLING_TOKENIZER" \
    --dataset-root "$INKLING_SHARDS" \
    --max-seq-len 2048 --device-batch-size 1 --total-batch-size 65536 \
    --gradient-checkpointing --no-compile \
    --num-iterations 1000 --save-every 200
```

Resume with the same run settings and `--resume-from-step STEP`. The checkpoint
provides the architecture and tokenizer, so omit `--inkling-config` and
`--inkling-tokenizer` on resume. The default checkpoint tag is `inkling_moe`.

This implementation uses PyTorch expert dispatch and tiled attention. Training
and loss evaluation use the native model API. Qualitative sampling recomputes
the prefix on each step. Paged decoding and upstream checkpoint compatibility
are outside this implementation.

## GPU throughput

`--moe-backend auto` selects grouped BF16 GEMMs on supported Hopper-or-newer
GPUs. Like Ling's Transformer Engine path, Inkling groups tokens by selected
expert before projecting. Inkling uses PyTorch grouped GEMMs with its existing
packed expert parameters, so the checkpoint has the same layout on either
backend. Use `--moe-backend torch` for the per-expert baseline or
`--moe-backend grouped_mm` to require the CUDA path. Unpacked static short
convolutions use depthwise convolution. Packed and dynamic paths retain their
segment-aware operations.

For a short throughput comparison, use the same shards, GPU allocation, batch
sizes and sequence length for both backends. Add `--perf`, use separate
`--model-tag` values, and set `--eval-every -1 --core-metric-every -1 --sample-every -1`.
The existing `scripts.analyze_training_perf` report compares steady-state
tokens per second and peak memory. Start with `--linear-cross-entropy-backend liger`
where Liger is installed, since the 200K vocabulary otherwise materializes a
large logits tensor. Compare `--no-compile` against the default compiler
setting after warm-up. If memory permits, try a larger
`--gradient-checkpointing-interval` to recompute fewer block visits.

For a representative eager Nsight capture, use `--no-compile --profile-start-step 10
--profile-steps 3` under the repo's existing profiling workflow. Inkling
reports local attention, global attention, sparse MoE, and both
post-sublayer convolutions separately. Ling's FlashAttention and KDA kernels
do not model Inkling's input-dependent relative bias and attention sinks.

## Initialize the 24-layer preset from Inkling 2 Mini

Supply a local snapshot of the original Inkling 2 Mini release, including
its tokenizer, config, safetensors index, and model shard. The base trainer
uses the snapshot's tokenizer. Pretokenize the corpus with that tokenizer.

```bash
torchrun --nproc_per_node=8 -m scripts.base_train \
    --inkling --inkling-teacher-path "$INKLING_SNAPSHOT" \
    --model-tag inkling_moe_mini --dataset-root "$INKLING_SHARDS" \
    --max-seq-len 2048 --device-batch-size 1 --total-batch-size 65536 \
    --gradient-checkpointing --num-iterations 1000 --save-every 200
```

This preset has **2.950B total parameters**, **0.685B active parameters** under
the one-visit counting convention, and **0.960B parameter applications** across
all passes. The 24 layers, middle 12 repeated three times, vocabulary, and
128 experts with top-8 routing match the teacher. The initializer keeps
the first 1,024 of 2,304 residual channels, the first 256 of 1,152 intermediate
channels in each expert, and the first three complete GQA groups (9 query
heads and 3 KV heads). It dequantizes selected NVFP4 and MXFP8 expert slices
in batches. The normal optimizer trains the resulting floating-point weights.

To resume, keep `--model-tag inkling_moe_mini`, add `--resume-from-step STEP`,
and omit `--inkling-teacher-path`. To train the same shape from scratch, use
`--inkling-tokenizer` and an `--inkling-config` JSON with these overrides.

```json
{
  "n_layers": 24,
  "block_size": 6,
  "core_start": 6,
  "core_end": 18,
  "n_heads": 9,
  "n_kv_groups": 3,
  "num_experts": 128,
  "num_experts_per_tok": 8,
  "moe_intermediate_size": 256
}
```
