# Inkling MoE pretraining

The from-scratch text-only preset has 2.594B stored parameters and 0.569B active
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

The launcher trains from scratch with the default `inkling_moe` tag. Set `MODEL_TAG` to keep separate runs in different checkpoint directories.

```bash
export DATASET_ROOT=/path/to/packed/shards
export INKLING_TOKENIZER=/path/to/tokenizer
bash bash/pretrain/inkling2/pretrain.sh
```

For a custom configuration, pass flags to the launcher or run the trainer directly.

```bash
torchrun --nproc_per_node=8 -m scripts.base_train \
    --inkling --inkling-tokenizer "$INKLING_TOKENIZER" \
    --dataset-root "$DATASET_ROOT" \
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
The existing `tools.analyze_training_perf` report compares steady-state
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
