# LeakyReLU + Legal Score-First TTT Port Candidate

## Status

This folder is an experimental port of the ideas described in the current top leaderboard README, adapted onto our existing PR315-derived 11-layer codebase.

It has **not** been rerun on `8xH100` yet, so this folder does **not** claim an official score.

## Ported Ideas

1. `LeakyReLU(0.5)^2` MLP activation
2. tighter default SWA cadence
3. smaller `BigramHash` default (`1536`)
4. longer warmdown default (`3500`)
5. a new legal score-first TTT mode:
   - score each non-overlapping validation chunk first under `torch.inference_mode()`
   - then adapt on that already-scored chunk with SGD + momentum
   - never train on the final chunk after it is scored

## New Knobs

```bash
ACTIVATION=leaky_relu_sq
LEAKY_RELU_SLOPE=0.5
TTT_MODE=legal_score_first
TTT_LR=0.002
TTT_EPOCHS=3
TTT_CHUNK_TOKENS=32768
TTT_MOMENTUM=0.9
TTT_BATCH_SEQS=32
TTT_GRAD_CLIP=1.0
TTT_FREEZE_BLOCKS=0
```

## Intended Run Shape

```bash
NUM_LAYERS=11 \
BIGRAM_VOCAB_SIZE=1536 \
XSA_LAST_N=4 \
EMA_ENABLED=1 EMA_DECAY=0.997 \
SWA_ENABLED=1 SWA_EVERY=50 \
ROPE_DIMS=16 LN_SCALE=1 \
ACTIVATION=leaky_relu_sq LEAKY_RELU_SLOPE=0.5 \
TTT_ENABLED=1 TTT_MODE=legal_score_first \
TTT_LR=0.002 TTT_EPOCHS=3 TTT_CHUNK_TOKENS=32768 \
TTT_FREEZE_BLOCKS=0 TTT_MOMENTUM=0.9 TTT_BATCH_SEQS=32 TTT_GRAD_CLIP=1.0 \
MUON_WD=0.04 ADAM_WD=0.04 \
MATRIX_LR=0.025 SCALAR_LR=0.025 TIED_EMBED_LR=0.035 \
MUON_MOMENTUM=0.99 MUON_MOMENTUM_WARMUP_START=0.92 \
MUON_MOMENTUM_WARMUP_STEPS=1500 WARMDOWN_ITERS=3500 \
ITERATIONS=9000 MAX_WALLCLOCK_SECONDS=600 EVAL_STRIDE=64 \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```

## Notes

- The legal TTT implementation here is a correctness-first port, not a throughput-optimized reproduction of the leaderboard leader.
- The older adaptive long-document LoRA TTT path still exists and can be selected by setting `TTT_MODE=adaptive_longdoc_lora`.
- The eager no-TTT eval fix from our prior branch is preserved so variable-length eval does not hit Dynamo recompile-limit failures.
