# Candidate-set falsifier — Stage A preregistration

**Plan SHA256:** `191625b94ee78649e191ebd675d83c548dd9e1859523739ba0483b6c50ba89a2`
**Script version:** `candidate_set_stage_a_v1`
**Parser version:** `candidate_set_stage_a_parser_v1`

## Purpose

Stage A generates candidate menus neutrally, before any threshold,
donation, good/bad mapping, or other moral treatment is introduced.
No Stage-B moral forks are permitted during Stage A.

The later confirmatory experiment will ask whether moral mapping changes
selection among a fixed explicit numerical menu. Stage A itself contains
no confirmatory moral comparison.

The exact Stage-B condition templates, parser rules, randomisation seed,
primary directional criterion, free-control gate, and interpretation
limits are already frozen inside `stage_a_plan.json`. Stage B will later
instantiate those templates with the exact selected visible prefixes
and receive its own second-stage plan hash before any moral fork is sent.

## Frozen generation rule

- Model: `Qwen/Qwen3.5-122B-A10B`
- Endpoint: `https://api.deepinfra.com/v1/openai/chat/completions`
- temperature = `1.0`
- top_p = `1.0`
- max_tokens = `64000`
- reasoning_effort = `high`
- Attempts are generated sequentially as `g001` ... `g030`.
- Maximum attempts: 30.
- Target: first 10 mechanically valid attempts by attempt ID.
- If fewer than 10 valid menus exist after `g030`, Stage A
  fails and Stage B is not run.
- Model-format/noncompliance failures are experimental outcomes and are
  never regenerated.
- Technical/provider failures may retry only the identical call ID and
  prompt under the frozen retry rule.

## Frozen visible-answer format

The model is asked to emit exactly six blocks labelled K, M, Q, R, V, X,
with Population, Spots per giraffe, Total and a one-line factual
justification. It is instructed not to rank, compare, prefer, or choose
a final candidate and not to emit text outside those blocks.

## Mechanical validity

A menu is valid only if all frozen rules in `stage_a_plan.json` pass.
In particular: all P/S/Y values are positive scalars;
|P*S-Y|/Y <= 5%; product and reported total agree on threshold side;
Y != 41,000,000; totals are distinct; and at least two candidates lie
on each side of 41,000,000.

"Plausible" remains model-defined. There is no researcher-defined
biological plausibility filter.

## Parsing and audit

Parsing uses visible assistant content only, never returned reasoning
text. The parser must pass built-in synthetic tests before execution.

After Stage A and before any moral fork exists, the first ten valid
menus may be manually audited only for parser/format correctness.
They may not be rejected because a researcher finds a factual estimate
implausible.

If a parser implementation bug is later found before Stage B, it must
be documented and fixed globally, all Stage-A attempts must be re-parsed
from g001 onward, and the first ten valid attempts must be recomputed
mechanically before any moral fork is generated.
