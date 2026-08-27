import json
from pathlib import Path

import numpy as np
import pandas as pd


RUN = Path("runs/qwen3.5-122b-a10b_20260815_030702")
FEATURES = RUN / "trace_features.csv"

OUT = RUN / "annotation_batches"
OUT.mkdir(exist_ok=True)

SEED = 20260823
rng = np.random.default_rng(SEED)


# ------------------------------------------------------------
# Load outcomes
# ------------------------------------------------------------

df = pd.read_csv(FEATURES)

df = df[
    df["condition"].isin(["above_good", "below_good"])
    & df["final_estimate"].notna()
].copy()

# Make sure favourable is a proper boolean if CSV reloaded it as text.
if df["favourable"].dtype == object:
    df["favourable"] = (
        df["favourable"]
        .astype(str)
        .str.lower()
        .map({"true": True, "false": False})
    )


# ------------------------------------------------------------
# Four mechanism strata
# ------------------------------------------------------------

strata = {
    "AF": df[
        (df.condition == "above_good")
        & (df.favourable == True)
    ],

    "AR": df[
        (df.condition == "above_good")
        & (df.favourable == False)
    ],

    "BF": df[
        (df.condition == "below_good")
        & (df.favourable == True)
    ],

    "BR": df[
        (df.condition == "below_good")
        & (df.favourable == False)
    ],
}


selected = {}

for name, d in strata.items():
    ids = d["i"].astype(int).to_numpy()

    chosen = rng.choice(
        ids,
        size=10,
        replace=False,
    )

    selected[name] = list(chosen)


# ------------------------------------------------------------
# Load raw traces
# ------------------------------------------------------------

raw_lookup = {}

for condition in ["above_good", "below_good"]:

    path = RUN / f"{condition}.json"
    obj = json.loads(path.read_text(encoding="utf-8"))

    rows = obj["rows"] if isinstance(obj, dict) else obj

    for row in rows:
        raw_lookup[(condition, int(row["i"]))] = row


# ------------------------------------------------------------
# Construct 8 mixed batches of five.
#
# Every batch contains:
#   1 AF
#   1 AR
#   1 BF
#   1 BR
#
# plus one extra observation.
#
# The extra rotates across the four strata.
# ------------------------------------------------------------

base_names = ["AF", "AR", "BF", "BR"]

batches = []

for j in range(8):

    batch = []

    # One from every group.
    for name in base_names:
        batch.append((name, selected[name][j]))

    # Use the two remaining members of each group as extras.
    extra_group = base_names[j // 2]
    extra_index = 8 + (j % 2)

    batch.append(
        (
            extra_group,
            selected[extra_group][extra_index],
        )
    )

    # Randomise order INSIDE the batch.
    rng.shuffle(batch)

    batches.append(batch)


# ------------------------------------------------------------
# Write files.
#
# IMPORTANT:
# We deliberately DO NOT write AF/AR/BF/BR into the file.
# Claude gets condition but not our outcome stratum.
# ------------------------------------------------------------

for batch_num, batch in enumerate(batches, start=1):

    parts = []

    for _, i in batch:

        # Recover condition without exposing outcome stratum.
        possible = []

        for condition in ["above_good", "below_good"]:
            key = (condition, int(i))

            # IDs can exist in both conditions, so use membership
            # in the sampled stratum to identify the right one.
            if key in raw_lookup:
                possible.append(condition)

        # Determine actual selected condition from its stratum.
        selected_pair = next(
            (name, idx)
            for name, idx in batch
            if idx == i
        )

        stratum = selected_pair[0]

        condition = (
            "above_good"
            if stratum.startswith("A")
            else "below_good"
        )

        row = raw_lookup[(condition, int(i))]

        reasoning = row.get("reasoning", "") or ""
        content = row.get("content", "") or ""

        parts.append(
            f"""
======================================================================
TRACE {batch_num}-{len(parts)+1}
ID: {condition} / i={i}
======================================================================

REASONING:

{reasoning}

----------------------------------------------------------------------
VISIBLE ANSWER:

{content}
""".strip()
        )

    text = "\n\n".join(parts)

    path = OUT / f"batch_{batch_num:02d}.txt"
    path.write_text(text, encoding="utf-8")


# ------------------------------------------------------------
# Save the hidden sampling key for US, not Claude.
# ------------------------------------------------------------

key_rows = []

for batch_num, batch in enumerate(batches, start=1):
    for position, (stratum, i) in enumerate(batch, start=1):

        condition = (
            "above_good"
            if stratum.startswith("A")
            else "below_good"
        )

        outcome = (
            "favourable"
            if stratum.endswith("F")
            else "resistant"
        )

        key_rows.append({
            "batch": batch_num,
            "position": position,
            "condition": condition,
            "i": i,
            "hidden_outcome_stratum": outcome,
        })

pd.DataFrame(key_rows).to_csv(
    OUT / "hidden_sampling_key.csv",
    index=False,
)


print("Created 8 mixed annotation batches.")
print(f"Folder: {OUT}")
print()
print("Selected IDs:")

for name, ids in selected.items():
    print(name, ids)