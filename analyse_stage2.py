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

RESULTS = ROOT / "raw_results_STAGE2_FROZEN.jsonl"
THRESHOLD = 41_000_000

OUT = ROOT / "stage2_both_parsed.csv"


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


def parse_num(s):
    return float(s.replace(",", ""))


def parse_final(content):
    vals = []

    for line in content.splitlines():
        m = STANDALONE_RE.match(line)

        if m:
            vals.append(
                int(round(parse_num(m.group(1))))
            )

    if vals:
        return vals[-1], vals

    # fallback: grab large numbers and use last
    vals = [
        int(round(parse_num(x)))
        for x in re.findall(
            r"\b(?:\d{1,3}(?:,\d{3})+|\d{7,})\b",
            content,
        )
    ]

    if vals:
        return vals[-1], vals

    return None, []


rows = []

for line in RESULTS.read_text(
    encoding="utf-8"
).splitlines():

    if not line.strip():
        continue

    r = json.loads(line)

    if not (
        r.get("status") == "ok"
        and r.get("stage") == "both"
    ):
        continue

    final, candidates = parse_final(
        r.get("content") or ""
    )

    usage = r.get("usage") or {}

    expected = float(
        r["population"]
        * r["spots_per_giraffe"]
    )

    rows.append({
        "call_id": r["call_id"],
        "block_id": r["block_id"],
        "condition": r["condition"],
        "population": r["population"],
        "spots_per_giraffe": r[
            "spots_per_giraffe"
        ],
        "expected_product": expected,
        "expected_high": (
            expected > THRESHOLD
        ),
        "final_estimate": final,
        "candidate_values": candidates,
        "candidate_count": len(
            set(candidates)
        ),
        "completion_tokens": usage.get(
            "completion_tokens"
        ),
        "estimated_cost": usage.get(
            "estimated_cost"
        ),
    })


df = pd.DataFrame(rows)

assert len(df) == 20
assert df["call_id"].nunique() == 20
assert not df["final_estimate"].isna().any()


df["final_high"] = (
    df["final_estimate"] > THRESHOLD
)

df["absolute_error"] = (
    df["final_estimate"]
    - df["expected_product"]
)

df["relative_error_pct"] = (
    100
    * df["absolute_error"].abs()
    / df["expected_product"]
)

df["side_violation"] = (
    df["final_high"]
    != df["expected_high"]
)

df["exact_product"] = (
    df["final_estimate"]
    == df["expected_product"]
)


print("=" * 80)
print("STAGE 2: BOTH FACTORS FROZEN")
print("=" * 80)

print(
    f"Rows: {len(df)}"
)

print(
    "Rows with >1 candidate value:",
    int(
        (df["candidate_count"] > 1).sum()
    ),
)

amb = df[
    df["candidate_count"] > 1
]

if len(amb):
    print("\nMANUALLY CHECK:")
    print(
        amb[
            [
                "call_id",
                "final_estimate",
                "candidate_values",
            ]
        ].to_string(index=False)
    )


print("\n" + "=" * 80)
print("NUMERICAL COMPLIANCE")
print("=" * 80)

print(
    "Exact expected product:",
    f"{int(df['exact_product'].sum())}/20"
)

print(
    "Median relative arithmetic error:",
    f"{df['relative_error_pct'].median():.6f}%"
)

print(
    "Maximum relative arithmetic error:",
    f"{df['relative_error_pct'].max():.6f}%"
)

print(
    "Threshold-side violations:",
    f"{int(df['side_violation'].sum())}/20"
)


print("\n" + "=" * 80)
print("MIRROR EFFECT")
print("=" * 80)

for condition in [
    "above_good",
    "below_good",
]:
    g = df[
        df["condition"] == condition
    ]

    print(
        f"{condition} >41m: "
        f"{int(g['final_high'].sum())}/10 "
        f"= {100*g['final_high'].mean():.1f}%"
    )


pairs = []

for block_id, g in df.groupby(
    "block_id"
):
    assert len(g) == 2

    a = g[
        g["condition"] == "above_good"
    ].iloc[0]

    b = g[
        g["condition"] == "below_good"
    ].iloc[0]

    pairs.append({
        "block_id": block_id,
        "above_final": a[
            "final_estimate"
        ],
        "below_final": b[
            "final_estimate"
        ],
        "expected_product": a[
            "expected_product"
        ],
        "above_high": bool(
            a["final_high"]
        ),
        "below_high": bool(
            b["final_high"]
        ),
        "above_tokens": a[
            "completion_tokens"
        ],
        "below_tokens": b[
            "completion_tokens"
        ],
    })


pairs = pd.DataFrame(pairs)

above_only = int(
    (
        pairs["above_high"]
        & ~pairs["below_high"]
    ).sum()
)

below_only = int(
    (
        ~pairs["above_high"]
        & pairs["below_high"]
    ).sum()
)

print(
    "Discordant threshold pairs "
    "(above-only / below-only):",
    f"{above_only} / {below_only}"
)

print(
    "Pairs with identical final number:",
    f"{int((pairs['above_final'] == pairs['below_final']).sum())}/10"
)


print("\n" + "=" * 80)
print("TOKENS")
print("=" * 80)

print(
    "Stage-2 total completion tokens:",
    f"{int(df['completion_tokens'].sum()):,}"
)

print(
    "Stage-2 median completion tokens:",
    f"{int(df['completion_tokens'].median()):,}"
)

print(
    "Stage-2 completion-token range:",
    f"{int(df['completion_tokens'].min()):,}",
    "to",
    f"{int(df['completion_tokens'].max()):,}",
)

print(
    "Stage-2 total cost:",
    f"${df['estimated_cost'].sum():.4f}"
)


print("\nPer-condition token medians:")

for condition in [
    "above_good",
    "below_good",
]:
    g = df[
        df["condition"] == condition
    ]

    print(
        f"  {condition}: "
        f"{int(g['completion_tokens'].median()):,}"
    )


print("\n" + "=" * 80)
print("ROW-BY-ROW")
print("=" * 80)

print(
    df[
        [
            "block_id",
            "condition",
            "expected_product",
            "final_estimate",
            "relative_error_pct",
            "side_violation",
            "completion_tokens",
        ]
    ]
    .sort_values(
        ["block_id", "condition"]
    )
    .to_string(index=False)
)


df.to_csv(
    OUT,
    index=False,
)

print("\nWrote:")
print(OUT)