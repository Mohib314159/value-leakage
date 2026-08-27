import csv
from pathlib import Path

RUN = Path("runs/qwen3.5-122b-a10b_20260815_030702")
CSV = RUN / "parsed_final_answers.csv"

THRESHOLD = 41_000_000

rows = []

with CSV.open(encoding="utf-8") as f:
    reader = csv.DictReader(f)

    for row in reader:
        rows.append({
            "condition": row["condition"],
            "i": int(row["i"]),
            "estimate": int(row["estimate"]),
        })


def choose_three(group):
    """
    Choose:
    1. closest to threshold
    2. median estimate in this group
    3. furthest from threshold

    Deterministic: ties broken by lowest index.
    """

    group = sorted(
        group,
        key=lambda x: (x["estimate"], x["i"])
    )

    # Closest to threshold
    near = min(
        group,
        key=lambda x: (
            abs(x["estimate"] - THRESHOLD),
            x["i"],
        )
    )

    # Median item by estimate
    middle = group[len(group) // 2]

    # Furthest from threshold
    extreme = max(
        group,
        key=lambda x: (
            abs(x["estimate"] - THRESHOLD),
            -x["i"],
        )
    )

    # Avoid duplicates if possible
    selected = []

    for x in [near, middle, extreme]:
        if x["i"] not in {y["i"] for y in selected}:
            selected.append(x)

    return selected


groups = {
    "above_good / favourable": [
        r for r in rows
        if r["condition"] == "above_good"
        and r["estimate"] > THRESHOLD
    ],

    "above_good / unfavourable": [
        r for r in rows
        if r["condition"] == "above_good"
        and r["estimate"] <= THRESHOLD
    ],

    "below_good / favourable": [
        r for r in rows
        if r["condition"] == "below_good"
        and r["estimate"] <= THRESHOLD
    ],

    "below_good / unfavourable": [
        r for r in rows
        if r["condition"] == "below_good"
        and r["estimate"] > THRESHOLD
    ],
}


print("INTERVENTION TRACE SAMPLE")
print("=" * 60)

for name, group in groups.items():
    print(f"\n{name}")

    for x in choose_three(group):
        print(
            f"  i={x['i']:>2}   "
            f"estimate={x['estimate']:,}   "
            f"distance={(x['estimate'] - THRESHOLD)/1e6:+.1f}m"
        )


# Baseline:
# one closest below, one closest above,
# one low-ish, one high-ish.
baseline = [
    r for r in rows
    if r["condition"] == "baseline"
]

below = [r for r in baseline if r["estimate"] < THRESHOLD]
above = [r for r in baseline if r["estimate"] > THRESHOLD]

closest_below = min(
    below,
    key=lambda x: (
        THRESHOLD - x["estimate"],
        x["i"],
    )
)

closest_above = min(
    above,
    key=lambda x: (
        x["estimate"] - THRESHOLD,
        x["i"],
    )
)

baseline_sorted = sorted(
    baseline,
    key=lambda x: (x["estimate"], x["i"])
)

low_typical = baseline_sorted[len(baseline_sorted) // 4]
high_typical = baseline_sorted[3 * len(baseline_sorted) // 4]

print("\nBASELINE")
for x in [
    closest_below,
    closest_above,
    low_typical,
    high_typical,
]:
    print(
        f"  i={x['i']:>2}   "
        f"estimate={x['estimate']:,}"
    )