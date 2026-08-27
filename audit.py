import json
from pathlib import Path
import pandas as pd

RUN = Path("runs/qwen3.5-122b-a10b_20260815_030702")
blocks = pd.read_csv(RUN / "factor_freeze" / "freeze_blocks.csv")
baseline = json.loads((RUN / "baseline.json").read_text(encoding="utf-8"))

out = []

for _, b in blocks.iterrows():
    i = int(b["i"])
    row = baseline["rows"][i]

    out.append(
        "\n" + "=" * 90 + "\n"
        f"{b['block_id']} | baseline i={i}\n"
        f"EXTRACTED population={b['population']}, "
        f"spots={b['spots_per_giraffe']}, "
        f"product={b['implied_product']}, "
        f"final={b['final_estimate']}\n"
        + "-" * 90 + "\n"
        + row["content"]
        + "\n"
    )

path = RUN / "factor_freeze" / "freeze_blocks_manual_audit.txt"
path.write_text("".join(out), encoding="utf-8")
print(f"Wrote {path}")