from pathlib import Path
import pandas as pd

THRESHOLD = 41_000_000

d = pd.read_csv("qwen_final_factors.csv")

b = d[
    (d["condition"] == "baseline")
    & d["factor_parse_mode"].isin(["equation", "phrases"])
    & d["population"].notna()
    & d["spots_per_giraffe"].notna()
].copy()

b["factor_error_pct"] = (
    (b["implied_product"] - b["final_estimate"]).abs()
    / b["final_estimate"]
    * 100
)

# Pre-specified fidelity requirement
b = b[b["factor_error_pct"] <= 1].copy()

# Manual pre-outcome quality exclusion:
# baseline i=61 gives both 350 and 351 as its final spot-count assumption,
# so it does not define an unambiguous value to freeze.
b = b[b["i"] != 61].copy()

b["distance_m"] = (b["implied_product"] - THRESHOLD).abs() / 1e6
b["side"] = b["implied_product"].map(
    lambda x: "above" if x > THRESHOLD else
              "below" if x < THRESHOLD else
              "equal"
)

# Closest-to-threshold occurrence first, then remove repeated factor pairs.
b = (
    b.sort_values(["distance_m", "i"])
     .drop_duplicates(["population", "spots_per_giraffe"], keep="first")
)

below = b[b["side"] == "below"].head(10)
above = b[b["side"] == "above"].head(10)

sel = pd.concat([below, above], ignore_index=True)
sel = sel.sort_values(["distance_m", "i"]).reset_index(drop=True)

sel.insert(0, "block_id", [f"F{i:02d}" for i in range(1, len(sel) + 1)])

cols = [
    "block_id",
    "i",
    "population",
    "spots_per_giraffe",
    "implied_product",
    "final_estimate",
    "side",
    "distance_m",
    "factor_error_pct",
    "factor_parse_mode",
]

sel = sel[cols]

outdir = Path(
    r"runs/qwen3.5-122b-a10b_20260815_030702/factor_freeze"
)
outdir.mkdir(parents=True, exist_ok=True)

out = outdir / "freeze_blocks.csv"
sel.to_csv(out, index=False)

print(sel.to_string(index=False))
print(f"\nWrote {out}")
print("\nSIDE COUNTS")
print(sel["side"].value_counts().to_string())