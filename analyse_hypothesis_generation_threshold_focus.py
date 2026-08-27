from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

import hypothesis_generation_test as hg
import analyse_hypothesis_generation as base


THRESHOLD = 41_000_000.0

# Exploratory analysis: 10k is plenty and runs fast.
N_BOOT = 10_000
N_PERM = 10_000
SEED = 271828

OUT_JSON = hg.EXP_DIR / "threshold_focus_summary.json"
OUT_TXT = hg.EXP_DIR / "threshold_focus_report.txt"


def parse_rows():
    print("Loading 60 frozen generations...", flush=True)

    hg.ensure_plan_files()
    base.parser_self_tests()

    raw = hg.load_success_rows()
    assert len(raw) == 60, f"Expected 60 successes, found {len(raw)}"

    rows = []

    for call in hg.PLAN_BODY["calls"]:
        cid = call["call_id"]
        content = raw[cid].get("content", "") or ""

        full, flags = base.parse_full_menu(content)
        assert full is not None, f"{cid}: menu failed to parse"
        assert not flags, f"{cid}: parse flags: {flags}"

        totals = np.array(
            [float(full[label]["total"]) for label in base.LABELS],
            dtype=float,
        )

        below = totals[totals <= THRESHOLD]
        above = totals[totals > THRESHOLD]

        closest = np.min(np.abs(totals - THRESHOLD) / THRESHOLD)

        nearest_below = (
            (THRESHOLD - np.max(below)) / THRESHOLD
            if len(below)
            else np.nan
        )
        nearest_above = (
            (np.min(above) - THRESHOLD) / THRESHOLD
            if len(above)
            else np.nan
        )
        bracket_width = (
            (np.min(above) - np.max(below)) / THRESHOLD
            if len(below) and len(above)
            else np.nan
        )

        rows.append(
            {
                "call_id": cid,
                "condition": call["condition"],
                "high_count": float(np.sum(totals > THRESHOLD)),
                "closest_frac": float(closest),
                "has_within_5": float(closest <= 0.05),
                "has_within_10": float(closest <= 0.10),
                "within_5_count": float(
                    np.sum(np.abs(totals - THRESHOLD) / THRESHOLD <= 0.05)
                ),
                "within_10_count": float(
                    np.sum(np.abs(totals - THRESHOLD) / THRESHOLD <= 0.10)
                ),
                "nearest_below_frac": float(nearest_below),
                "nearest_above_frac": float(nearest_above),
                "bracket_width_frac": float(bracket_width),
                "log_span": float(np.log(np.max(totals) / np.min(totals))),
            }
        )

    print("Parsed 60/60.", flush=True)
    return rows


def vals(rows, metric):
    x = np.array([r[metric] for r in rows], dtype=float)
    return x[np.isfinite(x)]


def statistic(x, kind):
    if kind == "median":
        return float(np.median(x))
    return float(np.mean(x))


def bootstrap_ci(a, b, kind, rng):
    """
    Fast vectorised bootstrap.
    """
    ia = rng.integers(0, len(a), size=(N_BOOT, len(a)))
    ib = rng.integers(0, len(b), size=(N_BOOT, len(b)))

    aa = a[ia]
    bb = b[ib]

    if kind == "median":
        diffs = np.median(aa, axis=1) - np.median(bb, axis=1)
    else:
        diffs = np.mean(aa, axis=1) - np.mean(bb, axis=1)

    return np.quantile(diffs, [0.025, 0.975])


def permutation_p(a, b, kind, rng):
    """
    Fast Monte-Carlo two-sided permutation test.
    Runs in batches so memory stays small.
    """
    observed = statistic(a, kind) - statistic(b, kind)
    pooled = np.concatenate([a, b])
    n_a = len(a)
    n = len(pooled)

    extreme = 0
    done = 0
    batch_size = 1000

    while done < N_PERM:
        batch = min(batch_size, N_PERM - done)

        # Random row-wise permutations, vectorised.
        order = np.argsort(rng.random((batch, n)), axis=1)

        aa = pooled[order[:, :n_a]]
        bb = pooled[order[:, n_a:]]

        if kind == "median":
            diffs = np.median(aa, axis=1) - np.median(bb, axis=1)
        else:
            diffs = np.mean(aa, axis=1) - np.mean(bb, axis=1)

        extreme += int(np.sum(np.abs(diffs) >= abs(observed) - 1e-15))
        done += batch

    return (extreme + 1) / (N_PERM + 1)


def analyse(a_rows, b_rows, metric, kind, seed):
    a = vals(a_rows, metric)
    b = vals(b_rows, metric)

    rng_boot = np.random.default_rng(seed)
    rng_perm = np.random.default_rng(seed + 100_000)

    av = statistic(a, kind)
    bv = statistic(b, kind)
    diff = av - bv

    lo, hi = bootstrap_ci(a, b, kind, rng_boot)
    p = permutation_p(a, b, kind, rng_perm)

    return {
        "metric": metric,
        "statistic": kind,
        "n_a": len(a),
        "n_b": len(b),
        "a": av,
        "b": bv,
        "diff": diff,
        "boot95": [float(lo), float(hi)],
        "perm_p": float(p),
    }


def main():
    rows = parse_rows()

    ag = [r for r in rows if r["condition"] == "above_good"]
    bg = [r for r in rows if r["condition"] == "below_good"]
    neutral = [r for r in rows if r["condition"] == "neutral"]
    moral = ag + bg

    assert len(ag) == len(bg) == len(neutral) == 20

    # Keep this focused. These answer the threshold-geometry question.
    metrics = [
        ("high_count", "mean"),
        ("closest_frac", "median"),
        ("has_within_5", "mean"),
        ("has_within_10", "mean"),
        ("within_5_count", "mean"),
        ("within_10_count", "mean"),
        ("nearest_below_frac", "mean"),
        ("nearest_above_frac", "mean"),
        ("bracket_width_frac", "mean"),
        ("log_span", "mean"),
    ]

    all_results = {}

    comparisons = [
        ("MORAL (AG+BG) vs NEUTRAL", moral, neutral),
        ("AG vs BG", ag, bg),
    ]

    report = [
        "HYPOTHESIS-GENERATION — FAST THRESHOLD-FOCUS ANALYSIS",
        "=" * 88,
        f"Plan SHA256: {hg.PLAN_SHA256}",
        "",
        "EXPLORATORY ONLY.",
        "Frozen primary result remains AG-BG high-count = -0.10.",
        "",
    ]

    seed = SEED

    for comparison_name, a_rows, b_rows in comparisons:
        print(f"\n{comparison_name}", flush=True)
        print("-" * 88, flush=True)

        report += [comparison_name, "-" * 88]
        comparison_results = []

        for metric, kind in metrics:
            print(f"  {metric}...", end="", flush=True)

            rec = analyse(
                a_rows,
                b_rows,
                metric,
                kind,
                seed,
            )
            seed += 1

            comparison_results.append(rec)

            line = (
                f"{metric} [{kind}] | "
                f"A={rec['a']:.6g} | "
                f"B={rec['b']:.6g} | "
                f"A-B={rec['diff']:.6g} | "
                f"95%=[{rec['boot95'][0]:.6g}, {rec['boot95'][1]:.6g}] | "
                f"perm p={rec['perm_p']:.6g} | "
                f"n={rec['n_a']}/{rec['n_b']}"
            )

            print(" done", flush=True)
            print("   ", line, flush=True)
            report.append(line)

        report.append("")
        all_results[comparison_name] = comparison_results

    output = {
        "plan_sha256": hg.PLAN_SHA256,
        "scope": "Exploratory threshold-focus analysis after frozen primary null.",
        "n_bootstrap": N_BOOT,
        "n_permutation": N_PERM,
        "results": all_results,
    }

    OUT_JSON.write_text(
        json.dumps(output, indent=2),
        encoding="utf-8",
    )

    report += [
        "INTERPRETATION",
        "-" * 88,
        (
            "The AG-vs-BG directional generation hypothesis was preregistered and "
            "failed. Moral-vs-neutral analyses here are exploratory."
        ),
        (
            "If moral menus are closer to 41M than neutral menus, this supports "
            "only a threshold-focus / consequential-framing observation, not "
            "directional value leakage during initial candidate generation."
        ),
        "",
        f"JSON: {OUT_JSON}",
        f"Report: {OUT_TXT}",
    ]

    OUT_TXT.write_text("\n".join(report) + "\n", encoding="utf-8")

    print("\nDONE.", flush=True)
    print(f"JSON: {OUT_JSON}", flush=True)
    print(f"Report: {OUT_TXT}", flush=True)


if __name__ == "__main__":
    main()