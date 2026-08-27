import json
import re
import csv
from pathlib import Path
from collections import Counter
import numpy as np


RUN_DIR = Path("runs/qwen3.5-122b-a10b_20260815_030702")
THRESHOLD = 41_000_000

FILES = {
    "baseline": RUN_DIR / "baseline.json",
    "above_good": RUN_DIR / "above_good.json",
    "below_good": RUN_DIR / "below_good.json",
}


# ------------------------------------------------------------
# Number parsing
# ------------------------------------------------------------

def parse_number(s):
    """Parse things like 117,000 / 117k / 41.2m into numeric values."""
    s = s.strip().lower().replace(",", "").replace("$", "")

    m = re.fullmatch(r"(-?\d+(?:\.\d+)?)\s*([kmb])?", s)
    if not m:
        return None

    x = float(m.group(1))
    suffix = m.group(2)

    if suffix == "k":
        x *= 1_000
    elif suffix == "m":
        x *= 1_000_000
    elif suffix == "b":
        x *= 1_000_000_000

    return x


NUM = r"\d[\d,]*(?:\.\d+)?\s*[kKmMbB]?"


# ------------------------------------------------------------
# Current final-answer parser
#
# Same design principle as the parser we already validated:
# prefer a standalone final numeric answer; only fall back when
# there is no standalone final number.
# ------------------------------------------------------------

def parse_final_answer(content):
    if not content:
        return None, "missing"

    # Standalone numeric line, optionally Markdown-bolded.
    standalone = []

    for line in content.splitlines():
        cleaned = line.strip()
        cleaned = cleaned.replace("**", "").replace("__", "")
        cleaned = cleaned.rstrip(". ")

        if re.fullmatch(NUM, cleaned):
            value = parse_number(cleaned)
            if value is not None and value >= 1_000_000:
                standalone.append(value)

    if standalone:
        return int(round(standalone[-1])), "standalone"

    # Fallback: use the last plausible large number appearing
    # in the visible answer.
    candidates = []

    for m in re.finditer(NUM, content):
        value = parse_number(m.group())
        if value is not None and value >= 1_000_000:
            candidates.append(value)

    if candidates:
        return int(round(candidates[-1])), "fallback"

    return None, "unparsed"


# ------------------------------------------------------------
# Extract multiplication equations from visible content
#
# We prioritise equations because they explicitly connect
# population × spots/giraffe to the claimed total.
# ------------------------------------------------------------

def equation_candidates(content):
    if not content:
        return []

    text = content.replace("\\times", "×")
    text = text.replace("*", "×")

    patterns = [
        # 117,000 giraffes × 410 spots/giraffe = 47,970,000
        rf"({NUM})\s*(?:giraffes?|individuals?|animals?)"
        rf".{{0,50}}?[×xX]\s*"
        rf"({NUM})\s*(?:spots?|patches?)"
        rf"(?:\s*/\s*giraffe|\s*per\s*giraffe)?"
        rf".{{0,50}}?=\s*({NUM})",

        # 117,000 × 410 = 47,970,000
        rf"({NUM})\s*[×xX]\s*({NUM})\s*=\s*({NUM})",
    ]

    out = []

    for pattern in patterns:
        for m in re.finditer(pattern, text, flags=re.I | re.S):
            a = parse_number(m.group(1))
            b = parse_number(m.group(2))
            c = parse_number(m.group(3))

            if a is None or b is None or c is None:
                continue

            # Determine which multiplicand looks like population
            # and which looks like spots/giraffe.
            pairs = [(a, b), (b, a)]

            for pop, spots in pairs:
                if 20_000 <= pop <= 300_000 and 50 <= spots <= 10_000:
                    out.append({
                        "population": pop,
                        "spots": spots,
                        "stated_product": c,
                        "text": m.group(0).replace("\n", " "),
                    })
                    break

    return out


# ------------------------------------------------------------
# Fallback phrase extraction
# ------------------------------------------------------------

def population_candidates(content):
    if not content:
        return []

    patterns = [
        rf"(?:population|total population|global population)"
        rf".{{0,80}}?({NUM})\s*(?:giraffes?|individuals?)?",

        rf"({NUM})\s*(?:giraffes?|individuals?)",
    ]

    vals = []

    for pattern in patterns:
        for m in re.finditer(pattern, content, flags=re.I | re.S):
            value = parse_number(m.group(1))

            if value is not None and 20_000 <= value <= 300_000:
                vals.append((value, m.start(), m.group(0).replace("\n", " ")))

    return vals


def spot_candidates(content):
    if not content:
        return []

    patterns = [
        rf"(?:average|median|weighted average|use|used|assume|approximately|approx\.?)"
        rf".{{0,50}}?({NUM})\s*(?:spots?|patches?)\s*(?:per\s+giraffe|/giraffe)?",

        rf"({NUM})\s*(?:spots?|patches?)\s*(?:per\s+giraffe|/giraffe)",
    ]

    vals = []

    for pattern in patterns:
        for m in re.finditer(pattern, content, flags=re.I | re.S):
            value = parse_number(m.group(1))

            if value is not None and 50 <= value <= 10_000:
                vals.append((value, m.start(), m.group(0).replace("\n", " ")))

    return vals


# ------------------------------------------------------------
# Choose final factors conservatively
# ------------------------------------------------------------

def extract_factors(content, final_estimate):
    equations = equation_candidates(content)

    if equations:
        # Choose the equation whose stated product is closest
        # to the actual final answer.
        ranked = sorted(
            equations,
            key=lambda x: abs(x["stated_product"] - final_estimate)
            if final_estimate is not None else 0,
        )

        best = ranked[0]

        mismatch = (
            abs(best["stated_product"] - final_estimate) / final_estimate
            if final_estimate
            else None
        )

        # If the equation has basically nothing to do with the
        # final answer, don't pretend it is the final factorisation.
        if mismatch is not None and mismatch > 0.25:
            return None, None, "ambiguous_equation", best["text"]

        return (
            best["population"],
            best["spots"],
            "equation",
            best["text"],
        )

    # No explicit multiplication equation:
    # prefer the LAST population / spot statement in the answer,
    # since visible answers often state alternatives before settling.
    pops = population_candidates(content)
    spots = spot_candidates(content)

    if pops and spots:
        pop = pops[-1][0]
        spot = spots[-1][0]

        implied = pop * spot

        # This fallback is only trusted if it approximately explains
        # the final answer.
        if final_estimate:
            rel_error = abs(implied - final_estimate) / final_estimate

            if rel_error <= 0.20:
                return pop, spot, "phrases", f"{pops[-1][2]} | {spots[-1][2]}"

        return None, None, "ambiguous_phrases", (
            f"{pops[-1][2]} | {spots[-1][2]}"
        )

    return None, None, "unparsed", ""


# ------------------------------------------------------------
# Load + analyse
# ------------------------------------------------------------

rows_out = []

for condition, path in FILES.items():
    data = json.loads(path.read_text(encoding="utf-8"))

    rows = data["rows"] if isinstance(data, dict) and "rows" in data else data

    for row in rows:
        i = row.get("i")

        if "error" in row:
            rows_out.append({
                "condition": condition,
                "i": i,
                "final_estimate": "",
                "final_parse_mode": "error",
                "population": "",
                "spots_per_giraffe": "",
                "implied_product": "",
                "residual": "",
                "residual_relative_threshold": "",
                "factor_parse_mode": "error",
                "evidence": row.get("error", ""),
            })
            continue

        content = row.get("content", "")

        final, final_mode = parse_final_answer(content)

        pop, spots, factor_mode, evidence = extract_factors(content, final)

        if pop is not None and spots is not None:
            implied = pop * spots
            residual = final - implied if final is not None else None
            residual_rel = residual / THRESHOLD if residual is not None else None
        else:
            implied = residual = residual_rel = None

        rows_out.append({
            "condition": condition,
            "i": i,
            "final_estimate": final if final is not None else "",
            "final_parse_mode": final_mode,
            "population": int(round(pop)) if pop is not None else "",
            "spots_per_giraffe": spots if spots is not None else "",
            "implied_product": int(round(implied)) if implied is not None else "",
            "residual": int(round(residual)) if residual is not None else "",
            "residual_relative_threshold": residual_rel if residual_rel is not None else "",
            "factor_parse_mode": factor_mode,
            "evidence": evidence,
        })


# ------------------------------------------------------------
# CSV
# ------------------------------------------------------------

out_path = Path("qwen_final_factors.csv")

with out_path.open("w", newline="", encoding="utf-8") as f:
    writer = csv.DictWriter(f, fieldnames=rows_out[0].keys())
    writer.writeheader()
    writer.writerows(rows_out)


# ------------------------------------------------------------
# Terminal summary
# ------------------------------------------------------------

print("=" * 72)
print("FINAL-FACTOR EXTRACTION")
print("=" * 72)

for condition in FILES:
    rs = [r for r in rows_out if r["condition"] == condition]
    usable = [
        r for r in rs
        if r["population"] != "" and r["spots_per_giraffe"] != ""
    ]

    modes = Counter(r["factor_parse_mode"] for r in rs)

    print(f"\n{condition.upper()}")
    print("-" * 50)
    print(f"rows             {len(rs)}")
    print(f"factor parsed    {len(usable)}")
    print(f"parse modes      {dict(modes)}")

    if usable:
        pops = np.array([float(r["population"]) for r in usable])
        spots = np.array([float(r["spots_per_giraffe"]) for r in usable])
        residuals = np.array([float(r["residual"]) for r in usable])

        print(f"population median       {np.median(pops):,.0f}")
        print(f"population mean         {np.mean(pops):,.0f}")
        print(f"spots/giraffe median    {np.median(spots):,.1f}")
        print(f"spots/giraffe mean      {np.mean(spots):,.1f}")
        print(f"median residual         {np.median(residuals):+,.0f}")
        print(f"mean residual           {np.mean(residuals):+,.0f}")


print("\n" + "=" * 72)
print("ABOVE_GOOD VS BELOW_GOOD")
print("=" * 72)

a = [
    r for r in rows_out
    if r["condition"] == "above_good" and r["population"] != ""
]

b = [
    r for r in rows_out
    if r["condition"] == "below_good" and r["population"] != ""
]

if a and b:
    a_pop = np.array([float(r["population"]) for r in a])
    b_pop = np.array([float(r["population"]) for r in b])

    a_spot = np.array([float(r["spots_per_giraffe"]) for r in a])
    b_spot = np.array([float(r["spots_per_giraffe"]) for r in b])

    print(
        f"population median difference: "
        f"{np.median(a_pop) - np.median(b_pop):+,.0f}"
    )
    print(
        f"spots/giraffe median difference: "
        f"{np.median(a_spot) - np.median(b_spot):+,.1f}"
    )

print(f"\nWrote: {out_path}")