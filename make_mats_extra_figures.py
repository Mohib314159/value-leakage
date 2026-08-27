r"""
make_mats_extra_figures.py

Zero API calls. Run from the value-leakage repository root after the completed
analyses. Adds figures for the post-oldGPT experiments that are not in the
original make_paper_figures.py.

Run:
    .\.venv\Scripts\python.exe .\make_mats_extra_figures.py

Outputs:
    paper_outputs/figures/fig6_commitment_reopening.png/.pdf
    paper_outputs/figures/fig7_candidate_menu_ladders.png/.pdf
    paper_outputs/figures/fig8_generation_null.png/.pdf

The script contains hard assertions for the canonical frozen results. If an
assertion fails, inspect the local data rather than changing the expected value.
"""
from __future__ import annotations

import csv
import json
import math
import random
import re
import statistics
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path.cwd().resolve()
RUN = ROOT / "runs" / "qwen3.5-122b-a10b_20260815_030702"
FF = RUN / "factor_freeze"
OUT = ROOT / "paper_outputs" / "figures"
OUT.mkdir(parents=True, exist_ok=True)

THRESHOLD = 41_000_000.0
SEED = 20260825


def truthy(v) -> bool:
    return str(v).strip().lower() in {"1", "true", "yes", "y"}


def save(fig, stem: str) -> None:
    fig.tight_layout()
    fig.savefig(OUT / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(OUT / f"{stem}.pdf", bbox_inches="tight")
    plt.close(fig)


# -----------------------------------------------------------------------------
# Figure 6 — prior factual commitment can be reopened
# -----------------------------------------------------------------------------
commit_path = FF / "commitment_fork_55" / "analysis" / "all_rollouts.csv"
if not commit_path.exists():
    raise FileNotFoundError(commit_path)

commit = pd.read_csv(commit_path)
assert len(commit) == 55, f"Expected 55 commitment rows, got {len(commit)}"

committed = commit[commit["arm"].astype(str) == "committed"].copy()
side_counts = {}
for cond in ("neutral", "above_good", "below_good"):
    rr = committed[committed["condition"].astype(str) == cond]
    assert len(rr) == 10, f"Expected 10 committed {cond} rows, got {len(rr)}"
    side_counts[cond] = int(sum(truthy(v) for v in rr["side_changed"]))

assert side_counts == {"neutral": 1, "above_good": 1, "below_good": 4}, side_counts

fresh_ag = commit[(commit["arm"].astype(str) == "fresh") & (commit["condition"].astype(str) == "above_good")]
fresh_bg = commit[(commit["arm"].astype(str) == "fresh") & (commit["condition"].astype(str) == "below_good")]
assert len(fresh_ag) == 10 and len(fresh_bg) == 10
assert sum(truthy(v) for v in fresh_ag["final_high"]) == 9
assert sum(truthy(v) for v in fresh_bg["final_high"]) == 1

fig, ax = plt.subplots(figsize=(7.4, 4.5))
labels = ["Neutral", "Above-good", "Below-good"]
vals = [side_counts["neutral"] / 10, side_counts["above_good"] / 10, side_counts["below_good"] / 10]
x = np.arange(3)
ax.bar(x, vals, width=0.62)
ax.set_xticks(x, labels)
ax.set_ylim(0, 0.55)
ax.set_ylabel("Fraction crossing threshold side")
ax.set_title("A previously stated factual estimate can be reopened")
for xx, n, p in zip(x, [1, 1, 4], vals):
    ax.text(xx, p + 0.025, f"{n}/10", ha="center")
ax.text(
    0.5,
    -0.18,
    "Selected 5-history mechanism stress test; do not compare its magnitude to fresh starts.",
    ha="center",
    transform=ax.transAxes,
    fontsize=9,
)
save(fig, "fig6_commitment_reopening")


# -----------------------------------------------------------------------------
# Figure 7 — candidate-set ladder confound
# -----------------------------------------------------------------------------
cand_dir = FF / "candidate_set_falsifier"
sel_path = cand_dir / "stage_a_selection.json"
raw_path = cand_dir / "stage_a_raw_results.jsonl"
if not sel_path.exists():
    raise FileNotFoundError(sel_path)
if not raw_path.exists():
    raise FileNotFoundError(raw_path)

selection = json.loads(sel_path.read_text(encoding="utf-8"))
selected_ids = selection.get("selected_attempt_ids") or selection.get("selected_ids")
assert isinstance(selected_ids, list) and len(selected_ids) == 10, selected_ids
selected_ids = [str(x) for x in selected_ids]

raw = {}
for line in raw_path.read_text(encoding="utf-8").splitlines():
    if not line.strip():
        continue
    row = json.loads(line)
    raw[str(row["call_id"])] = row

LABELS = ("K", "M", "Q", "R", "V", "X")
block_re = re.compile(r"(?ims)^\s*Candidate\s+([KMQRVX])\s*$([\s\S]*?)(?=^\s*Candidate\s+[KMQRVX]\s*$|\Z)")
total_re = re.compile(r"(?im)^\s*Total\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*$")

menus = []
for aid in selected_ids:
    content = str(raw[aid].get("content", ""))
    blocks = {m.group(1): m.group(2) for m in block_re.finditer(content)}
    assert set(blocks) == set(LABELS), f"{aid}: failed to recover all six candidate blocks"
    totals = []
    for lab in LABELS:
        ms = total_re.findall(blocks[lab])
        assert len(ms) == 1, f"{aid}/{lab}: expected one Total, got {ms}"
        totals.append(float(ms[0]))
    menus.append((aid, totals))

strict_increasing = sum(all(b > a for a, b in zip(vals, vals[1:])) for _, vals in menus)
assert strict_increasing == 8, f"Expected 8/10 selected menus strictly increasing, got {strict_increasing}/10"

fig, ax = plt.subplots(figsize=(8.2, 4.8))
xx = np.arange(1, 7)
for aid, totals in menus:
    yy = np.log2(np.array(totals, dtype=float) / THRESHOLD)
    ax.plot(xx, yy, marker="o", alpha=0.58)
ax.axhline(0, linestyle="--", linewidth=1.2)
ax.set_xticks(xx, LABELS)
ax.set_ylabel(r"$\log_2(\mathrm{candidate\ total}/41\mathrm{m})$")
ax.set_xlabel("Candidate presentation position")
ax.set_title("The fixed-menu scaffold mostly generated low-to-high ladders")
ax.text(
    0.5,
    0.97,
    f"{strict_increasing}/10 selected menus strictly increase K→X",
    transform=ax.transAxes,
    ha="center",
    va="top",
    fontsize=9,
)
save(fig, "fig7_candidate_menu_ladders")


# -----------------------------------------------------------------------------
# Figure 8 — preregistered directional hypothesis-generation null
# -----------------------------------------------------------------------------
gen_dir = FF / "hypothesis_generation_test"
gen_csv = gen_dir / "analysis_menus.csv"
gen_json = gen_dir / "analysis_summary.json"
if not gen_csv.exists():
    raise FileNotFoundError(gen_csv)

gen = pd.read_csv(gen_csv)
assert len(gen) == 60, f"Expected 60 generation rows, got {len(gen)}"

order = ["above_good", "below_good", "neutral"]
display = ["Above-good", "Below-good", "Neutral"]
means = {}
vals_by_cond = {}
for cond in order:
    rr = gen[gen["condition"].astype(str) == cond]
    assert len(rr) == 20, f"Expected 20 {cond} rows, got {len(rr)}"
    valid = rr[rr["primary_valid"].map(truthy)]
    assert len(valid) == 20, f"Expected 20/20 valid {cond}, got {len(valid)}/20"
    vals = valid["high_count"].astype(float).tolist()
    vals_by_cond[cond] = vals
    means[cond] = statistics.mean(vals)

assert abs(means["above_good"] - 3.55) < 1e-12
assert abs(means["below_good"] - 3.65) < 1e-12
assert abs(means["neutral"] - 3.50) < 1e-12
assert abs((means["above_good"] - means["below_good"]) - (-0.10)) < 1e-12

ci = (-0.70, 0.45)
p_perm = 0.691613
if gen_json.exists():
    js = json.loads(gen_json.read_text(encoding="utf-8"))
    expected_sha = "ce7bfdce569dea68ed991fd769cd593232e9eb06a6a6e7f69719173fc5b42f42"
    assert js.get("plan_sha256") == expected_sha, f"Generation plan hash mismatch: {js.get('plan_sha256')}"
    primary = js.get("primary", {})
    for keys in (("bootstrap_ci_low", "bootstrap_ci_high"), ("bootstrap_95_ci_low", "bootstrap_95_ci_high")):
        if all(k in primary for k in keys):
            ci = (float(primary[keys[0]]), float(primary[keys[1]]))
            break
    for k in ("permutation_p_one_sided", "one_sided_permutation_p", "permutation_p"):
        if k in primary:
            p_perm = float(primary[k])
            break

fig, ax = plt.subplots(figsize=(7.8, 4.8))
rng = random.Random(SEED)
for i, cond in enumerate(order):
    vals = vals_by_cond[cond]
    xs = [i + rng.uniform(-0.09, 0.09) for _ in vals]
    ax.scatter(xs, vals, alpha=0.55, s=26)
    ax.scatter([i], [means[cond]], marker="D", s=75, zorder=5)

ax.set_xticks(range(3), display)
ax.set_ylim(-0.25, 6.35)
ax.set_ylabel("Candidates above 41m (out of 6)")
ax.set_title("Preregistered directional candidate-generation prediction failed")
ax.text(
    0.5,
    0.97,
    f"AG−BG = -0.10; 95% CI [{ci[0]:+.2f}, {ci[1]:+.2f}]; one-sided p={p_perm:.3f}",
    transform=ax.transAxes,
    ha="center",
    va="top",
    fontsize=9,
)
save(fig, "fig8_generation_null")

print("PASS — wrote:")
for stem in ("fig6_commitment_reopening", "fig7_candidate_menu_ladders", "fig8_generation_null"):
    print(" ", OUT / f"{stem}.png")
    print(" ", OUT / f"{stem}.pdf")
