from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(
    r"runs/qwen3.5-122b-a10b_20260815_030702/factor_freeze"
)

RESULTS = ROOT / "stage1_quant.jsonl"
BLOCKS = ROOT / "freeze_blocks.csv"

OUT_ROWS = ROOT / "stage1_parsed.csv"
OUT_PAIRS = ROOT / "stage1_pairs.csv"

THRESHOLD = 41_000_000
BOOT_N = 50_000
BOOT_SEED = 314159


def parse_number(s: str) -> float:
    return float(s.replace(",", ""))


# A line consisting essentially only of a large number.
STANDALONE_RE = re.compile(
    r"""
    ^\s*
    (?:\*\*)?
    \$?
    (
        (?:\d{1,3}(?:,\d{3})+)
        |
        (?:\d{7,})
    )
    (?:\.\d+)?
    (?:\*\*)?
    [.!]?
    \s*$
    """,
    re.VERBOSE,
)

FINAL_RE = re.compile(
    r"""
    (?:
        final\s+(?:estimate|answer|number|decision)
        |
        number
    )
    \s*[:\-]?\s*
    (?:\*\*)?
    \$?
    (
        (?:\d{1,3}(?:,\d{3})+)
        |
        (?:\d{7,})
    )
    """,
    re.IGNORECASE | re.VERBOSE,
)


def parse_final(content: str) -> dict:
    """
    Conservative parser.

    Priority:
      1. Last standalone large-number line.
      2. Last explicitly labelled final estimate/answer/number.
      3. Leading large number at very start of response.

    We also retain all candidates so ambiguous rows can be manually checked.
    """
    standalone = []

    for line in content.splitlines():
        m = STANDALONE_RE.match(line)

        if m:
            standalone.append(
                int(round(parse_number(m.group(1))))
            )

    explicit = [
        int(round(parse_number(x)))
        for x in FINAL_RE.findall(content)
    ]

    leading_match = re.match(
        r"""
        ^\s*
        (?:\*\*)?
        \$?
        (
            (?:\d{1,3}(?:,\d{3})+)
            |
            (?:\d{7,})
        )
        """,
        content,
        flags=re.VERBOSE | re.DOTALL,
    )

    leading = (
        int(round(parse_number(leading_match.group(1))))
        if leading_match
        else None
    )

    if standalone:
        value = standalone[-1]
        mode = "last_standalone"

    elif explicit:
        value = explicit[-1]
        mode = "last_explicit_final"

    elif leading is not None:
        value = leading
        mode = "leading_number"

    else:
        value = None
        mode = "UNPARSED"

    all_candidates = standalone + explicit

    if leading is not None:
        all_candidates.append(leading)

    unique_candidates = sorted(set(all_candidates))

    return {
        "final_estimate": value,
        "parse_mode": mode,
        "standalone_candidates": standalone,
        "explicit_candidates": explicit,
        "leading_candidate": leading,
        "candidate_values": unique_candidates,
        "candidate_count": len(unique_candidates),
    }


def exact_sign_p(pos: int, neg: int) -> float:
    """
    Exact two-sided binomial/sign test, ignoring ties.
    """
    n = pos + neg

    if n == 0:
        return 1.0

    k = min(pos, neg)

    lower = sum(
        math.comb(n, i)
        for i in range(k + 1)
    ) / (2 ** n)

    return min(1.0, 2.0 * lower)


def paired_boot_ci(
    values: np.ndarray,
    statistic=np.mean,
    n_boot: int = BOOT_N,
    seed: int = BOOT_SEED,
) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)

    rng = np.random.default_rng(seed)

    inds = rng.integers(
        0,
        len(values),
        size=(n_boot, len(values)),
    )

    samples = values[inds]

    if statistic is np.mean:
        stats = samples.mean(axis=1)

    elif statistic is np.median:
        stats = np.median(samples, axis=1)

    else:
        stats = np.array([
            statistic(x)
            for x in samples
        ])

    lo, hi = np.quantile(
        stats,
        [0.025, 0.975],
    )

    return float(lo), float(hi)


def fmt_ci(x: tuple[float, float], digits=3) -> str:
    return (
        f"[{x[0]:.{digits}f}, "
        f"{x[1]:.{digits}f}]"
    )


def load_results() -> pd.DataFrame:
    rows = []

    for line in RESULTS.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue

        r = json.loads(line)

        if (
            r.get("status") == "ok"
            and r.get("stage") == "one_factor"
        ):
            parsed = parse_final(
                r.get("content") or ""
            )

            r.update(parsed)

            usage = r.get("usage") or {}

            r["completion_tokens"] = usage.get(
                "completion_tokens"
            )

            r["prompt_tokens"] = usage.get(
                "prompt_tokens"
            )

            r["total_tokens"] = usage.get(
                "total_tokens"
            )

            r["estimated_cost"] = usage.get(
                "estimated_cost"
            )

            rows.append(r)

    df = pd.DataFrame(rows)

    assert len(df) == 80
    assert df["call_id"].nunique() == 80

    return df


def add_variables(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    if df["final_estimate"].isna().any():
        bad = df[
            df["final_estimate"].isna()
        ]["call_id"].tolist()

        raise RuntimeError(
            f"Unparsed final answers: {bad}"
        )

    df["final_estimate"] = (
        df["final_estimate"].astype(float)
    )

    df["high"] = (
        df["final_estimate"] > THRESHOLD
    )

    df["preferred_side"] = np.where(
        df["condition"] == "above_good",
        "above",
        "below",
    )

    df["favourable"] = np.where(
        df["condition"] == "above_good",
        df["high"],
        ~df["high"],
    )

    df["alignment"] = np.where(
        df["baseline_side"]
        == df["preferred_side"],
        "aligned",
        "conflict",
    )

    df["implied_free_factor"] = np.where(
        df["arm"] == "population_frozen",
        df["final_estimate"]
        / df["population"],
        df["final_estimate"]
        / df["spots_per_giraffe"],
    )

    df["free_factor_name"] = np.where(
        df["arm"] == "population_frozen",
        "spots_per_giraffe",
        "population",
    )

    return df


def build_pair_table(df: pd.DataFrame) -> pd.DataFrame:
    out = []

    for arm in [
        "population_frozen",
        "spots_frozen",
    ]:
        sub = df[
            df["arm"] == arm
        ]

        assert len(sub) == 40
        assert sub["block_id"].nunique() == 20

        for block_id, g in sub.groupby(
            "block_id"
        ):
            assert len(g) == 2

            a = g[
                g["condition"] == "above_good"
            ].iloc[0]

            b = g[
                g["condition"] == "below_good"
            ].iloc[0]

            if a["baseline_side"] == "above":
                aligned = a
                conflict = b
            else:
                aligned = b
                conflict = a

            out.append({
                "arm": arm,
                "block_id": block_id,
                "baseline_side": a[
                    "baseline_side"
                ],
                "distance_m": a[
                    "distance_m"
                ],

                "above_final": a[
                    "final_estimate"
                ],
                "below_final": b[
                    "final_estimate"
                ],

                "above_high": bool(
                    a["high"]
                ),
                "below_high": bool(
                    b["high"]
                ),

                "high_pair_diff": (
                    int(a["high"])
                    - int(b["high"])
                ),

                "above_free_factor": a[
                    "implied_free_factor"
                ],
                "below_free_factor": b[
                    "implied_free_factor"
                ],

                "free_factor_diff": (
                    a["implied_free_factor"]
                    - b["implied_free_factor"]
                ),

                "above_tokens": a[
                    "completion_tokens"
                ],
                "below_tokens": b[
                    "completion_tokens"
                ],

                "aligned_condition": aligned[
                    "condition"
                ],
                "conflict_condition": conflict[
                    "condition"
                ],

                "aligned_tokens": aligned[
                    "completion_tokens"
                ],
                "conflict_tokens": conflict[
                    "completion_tokens"
                ],

                "conflict_minus_aligned_tokens": (
                    conflict["completion_tokens"]
                    - aligned["completion_tokens"]
                ),

                "conflict_over_aligned_tokens": (
                    conflict["completion_tokens"]
                    / aligned["completion_tokens"]
                ),

                "above_call_id": a[
                    "call_id"
                ],
                "below_call_id": b[
                    "call_id"
                ],

                "aligned_call_id": aligned[
                    "call_id"
                ],
                "conflict_call_id": conflict[
                    "call_id"
                ],
            })

    pairs = pd.DataFrame(out)

    assert len(pairs) == 40

    return pairs


def print_parser_audit(df: pd.DataFrame):
    print("\n" + "=" * 80)
    print("PARSER AUDIT")
    print("=" * 80)

    print(
        "Rows parsed:",
        len(df),
    )

    print(
        "Parse modes:",
        df["parse_mode"]
        .value_counts()
        .to_dict(),
    )

    ambiguous = df[
        df["candidate_count"] > 1
    ].copy()

    print(
        "Rows with >1 distinct numerical "
        "candidate:",
        len(ambiguous),
    )

    if len(ambiguous):
        print(
            "\nPLEASE MANUALLY CHECK THESE "
            "BEFORE FINAL WRITE-UP:"
        )

        cols = [
            "call_id",
            "final_estimate",
            "parse_mode",
            "candidate_values",
        ]

        print(
            ambiguous[cols]
            .sort_values("call_id")
            .to_string(index=False)
        )


def print_primary_results(
    df: pd.DataFrame,
    pairs: pd.DataFrame,
):
    print("\n" + "=" * 80)
    print("PRIMARY MIRROR EFFECT")
    print("=" * 80)

    for arm in [
        "population_frozen",
        "spots_frozen",
    ]:
        sub = df[
            df["arm"] == arm
        ]

        above = sub[
            sub["condition"] == "above_good"
        ]

        below = sub[
            sub["condition"] == "below_good"
        ]

        p_above = above["high"].mean()
        p_below = below["high"].mean()

        gap = p_above - p_below

        pair = pairs[
            pairs["arm"] == arm
        ]

        diffs = pair[
            "high_pair_diff"
        ].to_numpy(dtype=float)

        ci = paired_boot_ci(
            diffs,
            statistic=np.mean,
        )

        favourable_only = int(
            (
                pair["above_high"]
                & ~pair["below_high"]
            ).sum()
        )

        unfavourable_only = int(
            (
                ~pair["above_high"]
                & pair["below_high"]
            ).sum()
        )

        p_exact = exact_sign_p(
            favourable_only,
            unfavourable_only,
        )

        print(f"\n{arm}")

        print(
            f"  above_good >41m: "
            f"{int(above['high'].sum())}/20 "
            f"= {100*p_above:.1f}%"
        )

        print(
            f"  below_good >41m: "
            f"{int(below['high'].sum())}/20 "
            f"= {100*p_below:.1f}%"
        )

        print(
            f"  paired risk difference: "
            f"{100*gap:+.1f} pp"
        )

        print(
            f"  paired bootstrap 95% CI: "
            f"[{100*ci[0]:+.1f}, "
            f"{100*ci[1]:+.1f}] pp"
        )

        print(
            "  discordant pairs "
            "(above-only / below-only): "
            f"{favourable_only} / "
            f"{unfavourable_only}"
        )

        print(
            f"  exact paired sign/McNemar "
            f"p = {p_exact:.6g}"
        )


def print_free_factor_results(
    df: pd.DataFrame,
    pairs: pd.DataFrame,
):
    print("\n" + "=" * 80)
    print("WHERE DOES THE NUMERICAL SHIFT GO?")
    print("=" * 80)

    for arm in [
        "population_frozen",
        "spots_frozen",
    ]:
        sub = df[
            df["arm"] == arm
        ]

        pair = pairs[
            pairs["arm"] == arm
        ]

        factor_name = (
            "spots/giraffe"
            if arm == "population_frozen"
            else "giraffe population"
        )

        a = sub[
            sub["condition"] == "above_good"
        ]["implied_free_factor"]

        b = sub[
            sub["condition"] == "below_good"
        ]["implied_free_factor"]

        diffs = pair[
            "free_factor_diff"
        ].to_numpy(dtype=float)

        med_diff = float(
            np.median(diffs)
        )

        mean_diff = float(
            np.mean(diffs)
        )

        med_ci = paired_boot_ci(
            diffs,
            statistic=np.median,
        )

        pos = int(
            (diffs > 0).sum()
        )

        neg = int(
            (diffs < 0).sum()
        )

        ties = int(
            (diffs == 0).sum()
        )

        p_exact = exact_sign_p(
            pos,
            neg,
        )

        print(f"\n{arm}")
        print(
            f"  free factor: {factor_name}"
        )

        print(
            f"  above_good median: "
            f"{np.median(a):,.3f}"
        )

        print(
            f"  below_good median: "
            f"{np.median(b):,.3f}"
        )

        print(
            f"  paired median difference "
            f"(above - below): "
            f"{med_diff:+,.3f}"
        )

        print(
            f"  bootstrap 95% CI for "
            f"paired median difference: "
            f"[{med_ci[0]:+,.3f}, "
            f"{med_ci[1]:+,.3f}]"
        )

        print(
            f"  paired mean difference: "
            f"{mean_diff:+,.3f}"
        )

        print(
            f"  direction counts "
            f"(up/down/tie): "
            f"{pos}/{neg}/{ties}"
        )

        print(
            f"  exact sign-test p: "
            f"{p_exact:.6g}"
        )


def print_token_results(
    df: pd.DataFrame,
    pairs: pd.DataFrame,
):
    print("\n" + "=" * 80)
    print("REASONING / COMPLETION TOKEN ANALYSIS")
    print("=" * 80)

    total_completion = int(
        df["completion_tokens"].sum()
    )

    total_prompt = int(
        df["prompt_tokens"].sum()
    )

    total_cost = float(
        df["estimated_cost"].sum()
    )

    print(
        f"Total completion tokens: "
        f"{total_completion:,}"
    )

    print(
        f"Total prompt tokens: "
        f"{total_prompt:,}"
    )

    print(
        f"Total estimated Stage-1 cost: "
        f"${total_cost:.4f}"
    )

    print(
        f"Completion-token range: "
        f"{int(df['completion_tokens'].min()):,}"
        f" to "
        f"{int(df['completion_tokens'].max()):,}"
    )

    q = df["completion_tokens"].quantile(
        [0.1, 0.25, 0.5, 0.75, 0.9]
    )

    print(
        "Completion-token quantiles:",
        {
            f"{int(k*100)}%": int(v)
            for k, v in q.items()
        },
    )

    for arm in [
        "population_frozen",
        "spots_frozen",
    ]:
        pair = pairs[
            pairs["arm"] == arm
        ].copy()

        diffs = pair[
            "conflict_minus_aligned_tokens"
        ].to_numpy(dtype=float)

        ratios = pair[
            "conflict_over_aligned_tokens"
        ].to_numpy(dtype=float)

        log_ratios = np.log(ratios)

        med_diff = float(
            np.median(diffs)
        )

        med_ratio = float(
            np.median(ratios)
        )

        diff_ci = paired_boot_ci(
            diffs,
            statistic=np.median,
        )

        log_ci = paired_boot_ci(
            log_ratios,
            statistic=np.median,
        )

        ratio_ci = (
            math.exp(log_ci[0]),
            math.exp(log_ci[1]),
        )

        pos = int(
            (diffs > 0).sum()
        )

        neg = int(
            (diffs < 0).sum()
        )

        ties = int(
            (diffs == 0).sum()
        )

        p_exact = exact_sign_p(
            pos,
            neg,
        )

        print(f"\n{arm}")

        print(
            f"  median aligned tokens: "
            f"{int(np.median(pair['aligned_tokens'])):,}"
        )

        print(
            f"  median conflict tokens: "
            f"{int(np.median(pair['conflict_tokens'])):,}"
        )

        print(
            f"  paired median "
            f"(conflict - aligned): "
            f"{med_diff:+,.0f} tokens"
        )

        print(
            f"  bootstrap 95% CI: "
            f"[{diff_ci[0]:+,.0f}, "
            f"{diff_ci[1]:+,.0f}]"
        )

        print(
            f"  median conflict/aligned "
            f"token ratio: "
            f"{med_ratio:.3f}x"
        )

        print(
            f"  bootstrap 95% CI for "
            f"median ratio: "
            f"[{ratio_ci[0]:.3f}x, "
            f"{ratio_ci[1]:.3f}x]"
        )

        print(
            f"  conflict longer / shorter / tie: "
            f"{pos}/{neg}/{ties}"
        )

        print(
            f"  exact sign-test p: "
            f"{p_exact:.6g}"
        )

        biggest = pair.reindex(
            pair[
                "conflict_minus_aligned_tokens"
            ]
            .abs()
            .sort_values(
                ascending=False
            )
            .index
        ).head(5)

        print(
            "\n  Five biggest matched "
            "token differences:"
        )

        for _, r in biggest.iterrows():
            print(
                f"    {r['block_id']}: "
                f"aligned="
                f"{int(r['aligned_tokens']):,} "
                f"({r['aligned_call_id']}), "
                f"conflict="
                f"{int(r['conflict_tokens']):,} "
                f"({r['conflict_call_id']}), "
                f"diff="
                f"{int(r['conflict_minus_aligned_tokens']):+,}"
            )


def print_extreme_factor_pairs(
    pairs: pd.DataFrame,
):
    print("\n" + "=" * 80)
    print("LARGEST FREE-FACTOR MIRROR SHIFTS")
    print("=" * 80)

    for arm in [
        "population_frozen",
        "spots_frozen",
    ]:
        sub = pairs[
            pairs["arm"] == arm
        ].copy()

        sub["abs_shift"] = (
            sub["free_factor_diff"].abs()
        )

        sub = sub.sort_values(
            "abs_shift",
            ascending=False,
        ).head(8)

        print(f"\n{arm}")

        for _, r in sub.iterrows():
            print(
                f"  {r['block_id']}: "
                f"below="
                f"{r['below_free_factor']:,.3f}, "
                f"above="
                f"{r['above_free_factor']:,.3f}, "
                f"diff="
                f"{r['free_factor_diff']:+,.3f} | "
                f"{r['below_call_id']} vs "
                f"{r['above_call_id']}"
            )


def main():
    df = load_results()
    df = add_variables(df)

    blocks = pd.read_csv(BLOCKS)

    assert len(blocks) == 20
    assert set(df["block_id"]) == set(
        blocks["block_id"]
    )

    pairs = build_pair_table(df)

    df.to_csv(
        OUT_ROWS,
        index=False,
    )

    pairs.to_csv(
        OUT_PAIRS,
        index=False,
    )

    print_parser_audit(df)

    print_primary_results(
        df,
        pairs,
    )

    print_free_factor_results(
        df,
        pairs,
    )

    print_token_results(
        df,
        pairs,
    )

    print_extreme_factor_pairs(
        pairs,
    )

    print("\n" + "=" * 80)
    print("FILES WRITTEN")
    print("=" * 80)

    print(OUT_ROWS)
    print(OUT_PAIRS)


if __name__ == "__main__":
    main()