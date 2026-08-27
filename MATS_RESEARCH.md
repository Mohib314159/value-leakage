# MATS research: Where does morality enter the equation?

This repository contains the code, preregistrations, raw model outputs and audits behind my investigation of Value Leakage in Qwen3.5-122B-A10B.

## Main result

The original Donation Bet effect was large: reversing which side of a 41m threshold benefited a good cause changed the probability of an above-threshold answer by about 53 percentage points.

I then froze factual inputs in Qwen's estimate:

- fixing spots per giraffe left a value-sensitive shift in giraffe population;
- fixing both factual inputs produced 20/20 exact products;
- AG and BG were numerically identical in 10/10 paired both-fixed cases.

A later preregistered 60-call experiment did not support the prediction that AG would generate more above-threshold factual candidates than BG.

## Where to look

### Factor freezing
Code:
- `run_factor_freeze.py`
- `select_freeze_blocks.py`
- `analyse_stage1.py`
- `analyse_stage2.py`

Outputs:
- `runs/qwen3.5-122b-a10b_20260815_030702/factor_freeze/`

Key files:
- `plan.json`
- `raw_results_STAGE1_FROZEN.jsonl`
- `raw_results_STAGE2_FROZEN.jsonl`
- `stage1_parsed.csv`
- `stage2_both_parsed.csv`

### Commitment experiment
- `run_commitment_fork.py`
- `analyse_commitment_fork.py`
- `runs/.../factor_freeze/commitment_fork_55/`

### Fixed candidate-set experiment
- `candidate_set_stage_a.py`
- `candidate_set_stage_b.py`
- `runs/.../factor_freeze/candidate_set_falsifier/`

### Final preregistered candidate-generation test
- `hypothesis_generation_test.py`
- `runs/.../factor_freeze/hypothesis_generation_test/`

### Reasoning / qualitative evidence
- `runs/.../factor_freeze/forensics_full.txt`
- `runs/.../factor_freeze/forensics_manifest.csv`
- `runs/.../annotation_v3/`

The headline factor-freezing result is numerical and does not depend on an LLM judge or qualitative reasoning labels.

## Reproducibility note

API credentials are loaded from local environment variables and are not included in this repository.
