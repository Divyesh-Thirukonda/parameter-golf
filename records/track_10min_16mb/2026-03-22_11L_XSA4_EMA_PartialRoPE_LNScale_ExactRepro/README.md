## Exact Reproduction Path: PR315 Frontier Baseline

This folder exists to reproduce the checked-in PR315 frontier record as faithfully as possible before attempting any new leaderboard work.

Reference record:
- [2026-03-21_11L_XSA4_EMA_PartialRoPE_LateQAT_1.1248](/Users/divy/Downloads/paragolf/parameter-golf/records/track_10min_16mb/2026-03-21_11L_XSA4_EMA_PartialRoPE_LateQAT_1.1248)

Purpose:
- strip away custom codec logic
- strip away TTT logic
- keep the training script byte-for-byte aligned with the reference implementation
- verify exact runtime parity on the official Parameter Golf image before doing any further ML changes

## Included Files

- `train_gpt.py`
- `submission.json`

Fresh train logs are intentionally not included yet. This folder is a preflight reproduction path, not a submission.

## Expected Reference Behavior

From the PR315 reference README:
- `7051` steps in `600s`
- about `85ms/step`
- sliding-window `val_bpb` around `1.1248`
- total submission size around `15,612,308` bytes

## Required Gate

Do not modify this folder for new ideas until a fresh official run on the challenge image is close to the reference on:
- steps in `600s`
- peak memory
- total submission bytes
- final exact sliding-window `val_bpb`

## Canonical Launch

```bash
cd /workspace/parameter-golf/records/track_10min_16mb/2026-03-22_11L_XSA4_EMA_PartialRoPE_LNScale_ExactRepro

DATA_PATH=/workspace/parameter-golf/data/datasets/fineweb10B_sp1024 \
TOKENIZER_PATH=/workspace/parameter-golf/data/tokenizers/fineweb_1024_bpe.model \
torchrun --standalone --nproc_per_node=8 train_gpt.py
```
