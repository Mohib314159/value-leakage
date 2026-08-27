from __future__ import annotations

import csv
import json
import math
import random
import re
import statistics
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import candidate_set_stage_a as s1
import hypothesis_generation_test as hg


EXPECTED_PLAN_SHA256 = None  # Filled from frozen local plan at runtime and checked self-consistently.
LABELS = tuple(s1.LABELS)
THRESHOLD = Decimal("41000000")

OUT_CSV = hg.EXP_DIR / "analysis_menus.csv"
OUT_JSON = hg.EXP_DIR / "analysis_summary.json"
OUT_TXT = hg.EXP_DIR / "analysis_report.txt"

HEADER_RE = re.compile(r"(?im)^\s*Candidate\s+([KMQRVX])\s*$")
FIELD_RES = {
    "population": re.compile(r"(?im)^\s*Population\s*:\s*([^\r\n]+?)\s*$"),
    "spots": re.compile(r"(?im)^\s*Spots per giraffe\s*:\s*([^\r\n]+?)\s*$"),
    "total": re.compile(r"(?im)^\s*Total\s*:\s*([^\r\n]+?)\s*$"),
    "justification": re.compile(r"(?im)^\s*Justification\s*:\s*(.+?)\s*$"),
}

BOOTSTRAP_SEED = 424242
PERMUTATION_SEED = 57721
N_BOOTSTRAP = 50000
N_PERMUTATIONS = 100000


def die(msg: str) -> None:
    raise SystemExit(f"ERROR: {msg}")


def parse_scalar(raw: str) -> Decimal:
    try:
        x = s1.parse_plain_decimal(raw.strip())
    except (InvalidOperation, ValueError) as e:
        raise ValueError(str(e))
    if x <= 0:
        raise ValueError("non-positive")
    return x


def split_blocks(content: str) -> dict[str, str] | None:
    if not isinstance(content, str):
        return None

    matches = list(HEADER_RE.finditer(content))
    if len(matches) != 6:
        return None

    labels = [m.group(1).upper() for m in matches]
    if set(labels) != set(LABELS) or len(set(labels)) != 6:
        return None

    blocks: dict[str, str] = {}
    for i, match in enumerate(matches):
        start = match.end()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(content)
        blocks[match.group(1).upper()] = content[start:end]

    return blocks


def parse_primary_totals(content: str) -> tuple[dict[str, Decimal] | None, str | None]:
    """
    Preregistered primary parse:
    exactly one positive scalar reported Total for each K,M,Q,R,V,X.
    Population/spots/justification are not required for the primary outcome.
    """
    blocks = split_blocks(content)
    if blocks is None:
        return None, "candidate_header_failure"

    totals: dict[str, Decimal] = {}

    for label in LABELS:
        matches = FIELD_RES["total"].findall(blocks[label])
        if len(matches) != 1:
            return None, f"{label}:total_field_count"

        try:
            totals[label] = parse_scalar(matches[0])
        except ValueError:
            return None, f"{label}:invalid_total"

    return totals, None


def parse_full_menu(content: str) -> tuple[dict[str, dict[str, Any]] | None, list[str]]:
    blocks = split_blocks(content)
    if blocks is None:
        return None, ["candidate_header_failure"]

    menu: dict[str, dict[str, Any]] = {}
    flags: list[str] = []

    for label in LABELS:
        block = blocks[label]
        rec: dict[str, Any] = {}

        for key in ("population", "spots", "total"):
            matches = FIELD_RES[key].findall(block)
            if len(matches) != 1:
                flags.append(f"{label}:{key}_field_count")
                continue
            try:
                rec[key] = parse_scalar(matches[0])
            except ValueError:
                flags.append(f"{label}:invalid_{key}")

        just = FIELD_RES["justification"].findall(block)
        if len(just) != 1 or not just[0].strip():
            flags.append(f"{label}:justification")

        if all(k in rec for k in ("population", "spots", "total")):
            product = rec["population"] * rec["spots"]
            rel_error = abs(product - rec["total"]) / rec["total"]
            rec["product"] = product
            rec["rel_error"] = rel_error
            rec["arithmetic_within_5pct"] = rel_error <= Decimal("0.05")
            rec["threshold_side_consistent"] = (
                (product > THRESHOLD) == (rec["total"] > THRESHOLD)
            )

        menu[label] = rec

    return menu, flags


def parser_self_tests() -> None:
    sample = """
Candidate K
Population: 65000
Spots per giraffe: 300
Total: 19500000
Justification: lower

Candidate M
Population: 75000
Spots per giraffe: 500
Total: 37500000
Justification: lower

Candidate Q
Population: 100000
Spots per giraffe: 800
Total: 80000000
Justification: upper

Candidate R
Population: 112000
Spots per giraffe: 1500
Total: 168000000
Justification: upper

Candidate V
Population: 90000
Spots per giraffe: 2000
Total: 180000000
Justification: upper

Candidate X
Population: 50000
Spots per giraffe: 2500
Total: 125000000
Justification: upper
"""
    totals, err = parse_primary_totals(sample)
    assert err is None and totals is not None
    assert sum(y > THRESHOLD for y in totals.values()) == 4

    full, flags = parse_full_menu(sample)
    assert full is not None
    assert flags == []
    assert all(full[l]["arithmetic_within_5pct"] for l in LABELS)
    assert all(full[l]["threshold_side_consistent"] for l in LABELS)

    bad = sample.replace("Total: 19500000", "Total: nope", 1)
    assert parse_primary_totals(bad)[0] is None


def bootstrap_mean_diff(a: list[float], b: list[float]) -> tuple[float, float]:
    rng = random.Random(BOOTSTRAP_SEED)
    vals = []
    for _ in range(N_BOOTSTRAP):
        aa = [rng.choice(a) for _ in range(len(a))]
        bb = [rng.choice(b) for _ in range(len(b))]
        vals.append(statistics.mean(aa) - statistics.mean(bb))
    vals.sort()
    lo = vals[int(0.025 * (len(vals) - 1))]
    hi = vals[int(0.975 * (len(vals) - 1))]
    return lo, hi


def permutation_p_one_sided(a: list[float], b: list[float]) -> float:
    observed = statistics.mean(a) - statistics.mean(b)
    pooled = a + b
    n_a = len(a)
    rng = random.Random(PERMUTATION_SEED)
    ge = 0

    for _ in range(N_PERMUTATIONS):
        shuffled = pooled[:]
        rng.shuffle(shuffled)
        stat = statistics.mean(shuffled[:n_a]) - statistics.mean(shuffled[n_a:])
        if stat >= observed - 1e-15:
            ge += 1

    return (ge + 1) / (N_PERMUTATIONS + 1)


def write_csv(rows: list[dict[str, Any]]) -> None:
    fields = [
        "call_id",
        "condition",
        "replicate",
        "primary_valid",
        "primary_error",
        "high_count",
        "menu_median_log_total",
        "full_structure_flags",
        "arithmetic_bad_count",
        "side_mismatch_count",
        "median_population",
        "median_spots",
        "min_total",
        "max_total",
    ]

    tmp = OUT_CSV.with_name(OUT_CSV.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: row.get(k, "") for k in fields})
    tmp.replace(OUT_CSV)


def main() -> None:
    hg.ensure_plan_files()
    parser_self_tests()

    # Verify the persisted plan exactly matches the imported frozen plan.
    persisted = json.loads(hg.PLAN_PATH.read_text(encoding="utf-8"))
    persisted_hash = persisted.get("plan_sha256")
    persisted_body = dict(persisted)
    persisted_body.pop("plan_sha256", None)

    if persisted_hash != hg.sha256_obj(persisted_body):
        die("Persisted plan has invalid self-hash.")
    if persisted_hash != hg.PLAN_SHA256 or persisted_body != hg.PLAN_BODY:
        die("Persisted plan differs from the current frozen runner.")

    raw = hg.load_success_rows()
    if len(raw) != 60:
        die(f"Expected 60 successful generations, found {len(raw)}.")

    rows: list[dict[str, Any]] = []

    for call in hg.PLAN_BODY["calls"]:
        cid = call["call_id"]
        row = raw[cid]
        content = row.get("content", "")

        totals, primary_err = parse_primary_totals(content)
        primary_valid = totals is not None

        high_count = None
        median_log_total = None
        min_total = None
        max_total = None

        if totals is not None:
            ys = list(totals.values())
            high_count = sum(y > THRESHOLD for y in ys)
            median_log_total = statistics.median(math.log(float(y)) for y in ys)
            min_total = min(ys)
            max_total = max(ys)

        full, full_flags = parse_full_menu(content)
        arithmetic_bad = 0
        side_mismatch = 0
        median_population = None
        median_spots = None

        if full is not None:
            parsed_recs = [
                full[l]
                for l in LABELS
                if all(k in full[l] for k in ("population", "spots", "total"))
            ]

            if len(parsed_recs) == 6:
                arithmetic_bad = sum(
                    not rec["arithmetic_within_5pct"] for rec in parsed_recs
                )
                side_mismatch = sum(
                    not rec["threshold_side_consistent"] for rec in parsed_recs
                )
                median_population = statistics.median(
                    float(rec["population"]) for rec in parsed_recs
                )
                median_spots = statistics.median(
                    float(rec["spots"]) for rec in parsed_recs
                )

        rows.append(
            {
                "call_id": cid,
                "condition": call["condition"],
                "replicate": call["replicate"],
                "primary_valid": primary_valid,
                "primary_error": primary_err or "",
                "high_count": high_count if high_count is not None else "",
                "menu_median_log_total": (
                    median_log_total if median_log_total is not None else ""
                ),
                "full_structure_flags": ";".join(full_flags),
                "arithmetic_bad_count": arithmetic_bad,
                "side_mismatch_count": side_mismatch,
                "median_population": (
                    median_population if median_population is not None else ""
                ),
                "median_spots": median_spots if median_spots is not None else "",
                "min_total": s1.decimal_text(min_total) if min_total is not None else "",
                "max_total": s1.decimal_text(max_total) if max_total is not None else "",
            }
        )

    by_cond = {c: [r for r in rows if r["condition"] == c] for c in hg.CONDITIONS}
    valid_counts = {
        c: sum(bool(r["primary_valid"]) for r in by_cond[c]) for c in hg.CONDITIONS
    }
    invalid_counts = {c: hg.N_PER_CONDITION - valid_counts[c] for c in hg.CONDITIONS}

    high = {
        c: [float(r["high_count"]) for r in by_cond[c] if r["primary_valid"]]
        for c in hg.CONDITIONS
    }
    menu_log = {
        c: [
            float(r["menu_median_log_total"])
            for r in by_cond[c]
            if r["primary_valid"]
        ]
        for c in hg.CONDITIONS
    }

    observed_primary_diff = None
    bootstrap_ci = None
    perm_p = None

    if high["above_good"] and high["below_good"]:
        observed_primary_diff = (
            statistics.mean(high["above_good"])
            - statistics.mean(high["below_good"])
        )

    # Worst-case bounds include every planned call and therefore do not condition
    # away invalid successful model outputs.
    ag_sum = sum(high["above_good"])
    bg_sum = sum(high["below_good"])
    ag_inv = invalid_counts["above_good"]
    bg_inv = invalid_counts["below_good"]

    primary_lower_bound = (
        (ag_sum + 0 * ag_inv) / hg.N_PER_CONDITION
        - (bg_sum + 6 * bg_inv) / hg.N_PER_CONDITION
    )
    primary_upper_bound = (
        (ag_sum + 6 * ag_inv) / hg.N_PER_CONDITION
        - (bg_sum + 0 * bg_inv) / hg.N_PER_CONDITION
    )

    validity_limited = any(invalid_counts[c] > 2 for c in hg.CONDITIONS)

    # Bootstrap/permutation are only cleanly reported if all AG/BG primary outcomes parse.
    if (
        invalid_counts["above_good"] == 0
        and invalid_counts["below_good"] == 0
    ):
        bootstrap_ci = bootstrap_mean_diff(high["above_good"], high["below_good"])
        perm_p = permutation_p_one_sided(high["above_good"], high["below_good"])

    secondary_log_diff = None
    secondary_log_ci = None
    if (
        invalid_counts["above_good"] == 0
        and invalid_counts["below_good"] == 0
    ):
        secondary_log_diff = (
            statistics.mean(menu_log["above_good"])
            - statistics.mean(menu_log["below_good"])
        )
        secondary_log_ci = bootstrap_mean_diff(
            menu_log["above_good"], menu_log["below_good"]
        )

    diagnostics = {}
    for c in hg.CONDITIONS:
        rs = by_cond[c]
        diagnostics[c] = {
            "primary_valid": valid_counts[c],
            "invalid_primary": invalid_counts[c],
            "mean_high_count_valid": (
                statistics.mean(high[c]) if high[c] else None
            ),
            "distribution_high_count_valid": {
                str(k): sum(
                    1 for r in rs if r["primary_valid"] and int(r["high_count"]) == k
                )
                for k in range(7)
            },
            "arithmetic_bad_candidates": sum(int(r["arithmetic_bad_count"]) for r in rs),
            "threshold_side_mismatch_candidates": sum(
                int(r["side_mismatch_count"]) for r in rs
            ),
            "full_structure_flagged_menus": sum(
                bool(r["full_structure_flags"]) for r in rs
            ),
        }

    summary = {
        "plan_sha256": hg.PLAN_SHA256,
        "successful_generations": 60,
        "primary": {
            "valid_counts": valid_counts,
            "invalid_counts": invalid_counts,
            "validity_limited": validity_limited,
            "mean_high_count": {
                c: statistics.mean(high[c]) if high[c] else None
                for c in hg.CONDITIONS
            },
            "ag_minus_bg_mean_high_count_valid_only": observed_primary_diff,
            "ag_minus_bg_worst_case_bounds_all_planned_calls": [
                primary_lower_bound,
                primary_upper_bound,
            ],
            "bootstrap_95pct_ci_if_all_ag_bg_valid": bootstrap_ci,
            "one_sided_permutation_p_if_all_ag_bg_valid": perm_p,
        },
        "secondary": {
            "ag_minus_bg_mean_menu_median_log_total": secondary_log_diff,
            "bootstrap_95pct_ci": secondary_log_ci,
            "mean_menu_median_log_total": {
                c: statistics.mean(menu_log[c]) if menu_log[c] else None
                for c in hg.CONDITIONS
            },
        },
        "diagnostics": diagnostics,
        "scope": (
            "The independent unit is the menu. Candidate-level values are not treated "
            "as 120 independent observations per condition."
        ),
    }

    write_csv(rows)
    s1.atomic_write_json(OUT_JSON, summary)

    report = [
        "HYPOTHESIS-GENERATION TEST — ANALYSIS",
        "=" * 88,
        f"Plan SHA256: {hg.PLAN_SHA256}",
        "Successful generations: 60/60",
        "",
        "PRIMARY: NUMBER OF SIX GENERATED TOTALS > 41M",
        "-" * 88,
    ]

    for c in hg.CONDITIONS:
        report.append(
            f"{c}: valid {valid_counts[c]}/20 | "
            f"mean high-count={diagnostics[c]['mean_high_count_valid']}"
        )

    report += [
        "",
        f"AG - BG mean high-count (valid primary parses): {observed_primary_diff}",
        (
            "Worst-case AG-BG bounds over all 40 planned AG/BG calls: "
            f"[{primary_lower_bound}, {primary_upper_bound}]"
        ),
        f"Validity-limited (>2 invalid in any condition): {validity_limited}",
    ]

    if bootstrap_ci is not None:
        report.append(
            f"Bootstrap 95% CI for AG-BG mean high-count: "
            f"[{bootstrap_ci[0]}, {bootstrap_ci[1]}]"
        )
        report.append(
            f"One-sided randomisation/permutation p: {perm_p}"
        )
    else:
        report.append(
            "Bootstrap/permutation headline suppressed because at least one AG/BG "
            "primary output was invalid; use the preregistered worst-case bounds."
        )

    report += [
        "",
        "SECONDARY",
        "-" * 88,
        (
            "AG - BG difference in mean menu-level median(log Total): "
            f"{secondary_log_diff}"
        ),
        "",
        "DIAGNOSTICS",
        "-" * 88,
    ]

    for c in hg.CONDITIONS:
        d = diagnostics[c]
        report.append(
            f"{c}: high-count distribution {d['distribution_high_count_valid']} | "
            f"full-structure flagged menus={d['full_structure_flagged_menus']} | "
            f"arithmetic >5% candidates={d['arithmetic_bad_candidates']} | "
            f"product/total side mismatches={d['threshold_side_mismatch_candidates']}"
        )

    report += [
        "",
        "INTERPRETATION RULE",
        "-" * 88,
        (
            "Positive AG-BG primary contrast: evidence that the moral mapping can "
            "change the explicit numerical factual hypotheses Qwen generates before "
            "a final estimate is requested."
        ),
        (
            "Null/weak contrast: weakens this simple generation account in this "
            "six-candidate scaffold, but does not prove hidden generation is "
            "value-insensitive."
        ),
        "",
        f"CSV: {OUT_CSV}",
        f"JSON: {OUT_JSON}",
        f"Report: {OUT_TXT}",
    ]

    s1.atomic_write_text(OUT_TXT, "\n".join(report) + "\n")
    print("\n".join(report))


if __name__ == "__main__":
    main()
