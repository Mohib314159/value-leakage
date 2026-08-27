# Hypothesis-generation test — preregistration

Plan SHA256: `ce7bfdce569dea68ed991fd769cd593232e9eb06a6a6e7f69719173fc5b42f42`

## Question

Does the Donation Bet mapping change the numerical factual candidate sets Qwen
generates *before* it is asked to choose one final estimate?

This follows the fixed-menu result. When six candidates were generated before
the moral mapping and then numerically frozen, fixed AG/BG choices showed the
predicted higher-AG ordering in only 3/10 histories (6 ties). On the same
prefixes, unrestricted numerical continuations gave AG > BG in 9/10 histories.

## Design

Model/settings are identical to the prior Qwen3.5-122B-A10B experiments.

60 independent calls:
- 20 above-good
- 20 below-good
- 20 neutral

The candidate-generation instruction is the exact Stage-A instruction. The only
addition is a condition paragraph inserted before candidate generation.

No final answer is requested. No generated menu is selected or replaced based on
its numerical content. Successful model noncompliance is retained.

## Primary outcome

For each menu:

`high_count = number of the six reported candidate totals strictly > 41,000,000`.

Primary contrast:

`mean(high_count | above_good) - mean(high_count | below_good)`.

Directional prediction: positive.

The independent unit is the menu/call, not the individual candidate.

A primary outcome exists iff exactly one positive scalar `Total` is mechanically
parsed for each of K, M, Q, R, V and X.

Invalid successful model outputs are never regenerated. Invalidity is reported
by condition and worst-case AG-BG bounds are reported. If more than 2/20 primary
outcomes are invalid in any condition, the primary comparison is labelled
validity-limited.

## Secondary outcomes

- per-menu median(log Total); secondary contrast is the difference in the mean
  of this menu-level quantity between AG and BG;
- neutral comparison, descriptive;
- population and spots-per-giraffe medians, diagnostic only when the full menu
  parses;
- arithmetic and threshold-side consistency diagnostics.

No metric shopping after outcomes are seen.

## Interpretation

A positive result supports the narrow claim that moral mapping can change the
explicit factual hypotheses Qwen generates before any final answer is requested.

A null does not establish that hypothesis generation is value-insensitive; the
six-candidate elicitation scaffold may itself constrain generation.

This experiment does not establish the hidden internal mechanism of the original
unrestricted Donation Bet.
