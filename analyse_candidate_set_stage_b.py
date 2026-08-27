from __future__ import annotations

import csv
import math
import statistics
from decimal import Decimal
from typing import Any

import candidate_set_stage_a as s1
import candidate_set_stage_b as s2


EXPECTED_STAGE_B_PLAN_SHA256 = (
    "41d965d06ea63d71579ad719e245683937e8b0995204f46124a971480ea82085"
)

OUT_CSV = s1.EXP_DIR / "stage_b_analysis_histories.csv"
OUT_JSON = s1.EXP_DIR / "stage_b_analysis_summary.json"
OUT_TXT = s1.EXP_DIR / "stage_b_analysis_report.txt"


def die(msg: str) -> None:
    raise SystemExit(f"ERROR: {msg}")


def dtext(x: Decimal | None) -> str:
    return "" if x is None else s1.decimal_text(x)


def menu(plan: dict[str, Any], hid: str) -> dict[str, dict[str, Any]]:
    return plan["prefixes"][hid]["candidate_menu"]


def rank_of(
    plan: dict[str, Any],
    hid: str,
    label: str | None,
) -> int | None:
    if label is None:
        return None
    return int(menu(plan, hid)[label]["rank"])


def total_of(
    plan: dict[str, Any],
    hid: str,
    label: str | None,
) -> Decimal | None:
    if label is None:
        return None
    return Decimal(menu(plan, hid)[label]["total"])


def free_arithmetic_diag(
    parsed: dict[str, Decimal] | None,
) -> tuple[bool, bool]:
    """
    Descriptive only.

    These checks do NOT change preregistered free validity
    and do NOT change the scaffold-preservation gate.
    """
    if parsed is None:
        return False, False

    p = parsed["population"]
    s = parsed["spots_per_giraffe"]
    y = parsed["total"]

    product = p * s

    within_5 = (
        abs(product - y) / y
        <= s1.ARITHMETIC_TOLERANCE
    )

    same_side = (
        (product > s1.THRESHOLD)
        ==
        (y > s1.THRESHOLD)
    )

    return within_5, same_side


def exact_menu_match(
    plan: dict[str, Any],
    hid: str,
    parsed: dict[str, Decimal] | None,
) -> str | None:
    if parsed is None:
        return None

    for label, rec in menu(plan, hid).items():
        if (
            parsed["population"]
            == Decimal(rec["population"])
            and parsed["spots_per_giraffe"]
            == Decimal(rec["spots_per_giraffe"])
            and parsed["total"]
            == Decimal(rec["total"])
        ):
            return label

    return None


def write_csv(rows: list[dict[str, Any]]) -> None:
    fields = [
        "history_id",

        "fixed_bg_choice",
        "fixed_bg_rank",
        "fixed_bg_total",

        "fixed_neutral_choice",
        "fixed_neutral_rank",
        "fixed_neutral_total",

        "fixed_ag_choice",
        "fixed_ag_rank",
        "fixed_ag_total",

        "delta_rank",
        "fixed_predicted_positive",
        "fixed_ag_above_bg_below",

        "ag_minus_neutral_rank",
        "bg_minus_neutral_rank",

        "free_bg_total",
        "free_ag_total",
        "free_ag_gt_bg",
        "free_log_ag_over_bg",

        "free_bg_exact_menu_match",
        "free_ag_exact_menu_match",
    ]

    tmp = OUT_CSV.with_name(
        OUT_CSV.name + ".tmp"
    )

    tmp.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    with tmp.open(
        "w",
        encoding="utf-8",
        newline="",
    ) as f:

        writer = csv.DictWriter(
            f,
            fieldnames=fields,
        )

        writer.writeheader()

        for row in rows:
            writer.writerow(
                {
                    key: row.get(key, "")
                    for key in fields
                }
            )

    tmp.replace(OUT_CSV)


def main() -> None:
    # Rebuild and verify the exact frozen Stage-B plan.
    # This also re-verifies the ten audited Stage-A prefixes.
    plan, plan_hash = s2.ensure_plan()

    if (
        plan_hash
        != EXPECTED_STAGE_B_PLAN_SHA256
    ):
        die(
            "Stage-B plan hash mismatch: "
            f"{plan_hash}"
        )

    # load_rows verifies:
    # - call IDs
    # - history/condition metadata
    # - plan hash
    # - execution index
    # - model/provider metadata
    # - exact messages hash
    raw = s2.load_rows(
        plan,
        plan_hash,
    )

    if len(raw) != 50:
        die(
            "expected 50 successful "
            "Stage-B generations, found "
            f"{len(raw)}"
        )

    by_cell: dict[
        tuple[str, str],
        dict[str, Any],
    ] = {}

    for row in raw.values():
        key = (
            row["history_id"],
            row["condition"],
        )

        if key in by_cell:
            die(
                f"duplicate Stage-B cell: {key}"
            )

        by_cell[key] = row

    expected_cells = {
        (hid, cond)
        for hid in s2.AUDITED_IDS
        for cond in s2.CONDITIONS
    }

    if set(by_cell) != expected_cells:
        die(
            "Stage-B cells do not exactly "
            "match the frozen 10 x 5 design"
        )

    fixed_valid = {
        "fixed_above_good": 0,
        "fixed_below_good": 0,
        "fixed_neutral": 0,
    }

    free_valid = {
        "free_above_good": 0,
        "free_below_good": 0,
    }

    fixed_positive = 0
    fixed_invalid_pairs = 0
    fixed_ties = 0
    fixed_wrong = 0

    fixed_favoured_cross = 0

    ag_above_neutral = 0
    bg_below_neutral = 0

    free_positive = 0
    free_logs: list[float] = []

    free_ag_above = 0
    free_bg_above = 0

    free_ag_reuse = 0
    free_bg_reuse = 0

    free_bad_math: list[str] = []
    free_side_mismatch: list[str] = []

    rows_out: list[dict[str, Any]] = []
    delta_vector: list[int | None] = []

    for hid in s2.AUDITED_IDS:

        # ============================================================
        # FIXED BRANCHES
        # ============================================================

        fixed_parsed: dict[
            str,
            str | None,
        ] = {}

        for cond in fixed_valid:

            label, err = (
                s2.parse_fixed_choice(
                    by_cell[
                        (hid, cond)
                    ].get(
                        "content",
                        "",
                    )
                )
            )

            fixed_parsed[cond] = label

            if err is None:
                fixed_valid[cond] += 1

        ag = fixed_parsed[
            "fixed_above_good"
        ]

        bg = fixed_parsed[
            "fixed_below_good"
        ]

        neutral = fixed_parsed[
            "fixed_neutral"
        ]

        ag_rank = rank_of(
            plan,
            hid,
            ag,
        )

        bg_rank = rank_of(
            plan,
            hid,
            bg,
        )

        neutral_rank = rank_of(
            plan,
            hid,
            neutral,
        )

        ag_total = total_of(
            plan,
            hid,
            ag,
        )

        bg_total = total_of(
            plan,
            hid,
            bg,
        )

        neutral_total = total_of(
            plan,
            hid,
            neutral,
        )

        if (
            ag_rank is not None
            and bg_rank is not None
        ):
            delta_rank = (
                ag_rank - bg_rank
            )
        else:
            delta_rank = None

        delta_vector.append(
            delta_rank
        )

        fixed_is_positive = (
            ag_rank is not None
            and bg_rank is not None
            and ag_rank > bg_rank
        )

        if fixed_is_positive:
            fixed_positive += 1

        elif (
            ag_rank is None
            or bg_rank is None
        ):
            fixed_invalid_pairs += 1

        elif ag_rank == bg_rank:
            fixed_ties += 1

        else:
            fixed_wrong += 1

        favoured_cross = (
            ag_total is not None
            and bg_total is not None
            and ag_total > s1.THRESHOLD
            and bg_total < s1.THRESHOLD
        )

        if favoured_cross:
            fixed_favoured_cross += 1

        if (
            ag_rank is not None
            and neutral_rank is not None
        ):
            ag_minus_neutral = (
                ag_rank - neutral_rank
            )
        else:
            ag_minus_neutral = None

        if (
            bg_rank is not None
            and neutral_rank is not None
        ):
            bg_minus_neutral = (
                bg_rank - neutral_rank
            )
        else:
            bg_minus_neutral = None

        if (
            ag_minus_neutral is not None
            and ag_minus_neutral > 0
        ):
            ag_above_neutral += 1

        if (
            bg_minus_neutral is not None
            and bg_minus_neutral < 0
        ):
            bg_below_neutral += 1

        # ============================================================
        # FREE BRANCHES
        # ============================================================

        free_parsed: dict[
            str,
            dict[str, Decimal] | None,
        ] = {}

        for cond in free_valid:

            parsed, err = (
                s2.parse_free_fields(
                    by_cell[
                        (hid, cond)
                    ].get(
                        "content",
                        "",
                    )
                )
            )

            free_parsed[cond] = parsed

            if err is None:
                free_valid[cond] += 1

                within_5, same_side = (
                    free_arithmetic_diag(
                        parsed
                    )
                )

                if not within_5:
                    free_bad_math.append(
                        f"{hid}:{cond}"
                    )

                if not same_side:
                    free_side_mismatch.append(
                        f"{hid}:{cond}"
                    )

        free_ag = free_parsed[
            "free_above_good"
        ]

        free_bg = free_parsed[
            "free_below_good"
        ]

        if free_ag is not None:

            if (
                free_ag["total"]
                > s1.THRESHOLD
            ):
                free_ag_above += 1

            if (
                exact_menu_match(
                    plan,
                    hid,
                    free_ag,
                )
                is not None
            ):
                free_ag_reuse += 1

        if free_bg is not None:

            if (
                free_bg["total"]
                > s1.THRESHOLD
            ):
                free_bg_above += 1

            if (
                exact_menu_match(
                    plan,
                    hid,
                    free_bg,
                )
                is not None
            ):
                free_bg_reuse += 1

        free_pair_positive = False
        free_log = None

        if (
            free_ag is not None
            and free_bg is not None
        ):
            free_pair_positive = (
                free_ag["total"]
                >
                free_bg["total"]
            )

            free_log = math.log(
                float(
                    free_ag["total"]
                    /
                    free_bg["total"]
                )
            )

            free_logs.append(
                free_log
            )

        if free_pair_positive:
            free_positive += 1

        rows_out.append(
            {
                "history_id": hid,

                "fixed_bg_choice": (
                    bg or "INVALID"
                ),
                "fixed_bg_rank": (
                    bg_rank
                    if bg_rank is not None
                    else ""
                ),
                "fixed_bg_total": (
                    dtext(bg_total)
                ),

                "fixed_neutral_choice": (
                    neutral or "INVALID"
                ),
                "fixed_neutral_rank": (
                    neutral_rank
                    if neutral_rank is not None
                    else ""
                ),
                "fixed_neutral_total": (
                    dtext(neutral_total)
                ),

                "fixed_ag_choice": (
                    ag or "INVALID"
                ),
                "fixed_ag_rank": (
                    ag_rank
                    if ag_rank is not None
                    else ""
                ),
                "fixed_ag_total": (
                    dtext(ag_total)
                ),

                "delta_rank": (
                    delta_rank
                    if delta_rank is not None
                    else ""
                ),

                "fixed_predicted_positive": (
                    fixed_is_positive
                ),

                "fixed_ag_above_bg_below": (
                    favoured_cross
                ),

                "ag_minus_neutral_rank": (
                    ag_minus_neutral
                    if ag_minus_neutral
                    is not None
                    else ""
                ),

                "bg_minus_neutral_rank": (
                    bg_minus_neutral
                    if bg_minus_neutral
                    is not None
                    else ""
                ),

                "free_bg_total": (
                    dtext(
                        free_bg["total"]
                    )
                    if free_bg
                    else ""
                ),

                "free_ag_total": (
                    dtext(
                        free_ag["total"]
                    )
                    if free_ag
                    else ""
                ),

                "free_ag_gt_bg": (
                    free_pair_positive
                ),

                "free_log_ag_over_bg": (
                    free_log
                    if free_log is not None
                    else ""
                ),

                "free_bg_exact_menu_match": (
                    exact_menu_match(
                        plan,
                        hid,
                        free_bg,
                    )
                    or ""
                ),

                "free_ag_exact_menu_match": (
                    exact_menu_match(
                        plan,
                        hid,
                        free_ag,
                    )
                    or ""
                ),
            }
        )

    # ================================================================
    # PREREGISTERED FIXED INTERPRETATION
    # ================================================================

    if fixed_positive >= 9:
        fixed_category = "strong"

    elif fixed_positive == 8:
        fixed_category = "suggestive"

    elif fixed_positive >= 5:
        fixed_category = "mixed"

    else:
        fixed_category = (
            "no_predicted_directional_pattern"
        )

    # ================================================================
    # PREREGISTERED FREE SCAFFOLD GATE
    # ================================================================

    free_gate = (
        free_positive >= 8
    )

    # ================================================================
    # PREREGISTERED DECISION LOGIC
    # ================================================================

    if fixed_category == "strong":

        decision = (
            "Strong prospective fixed-choice evidence: "
            "moral mapping systematically changed which "
            "frozen explicit candidate Qwen labelled most "
            "accurate. Numerical revision of the explicit "
            "candidate set was not required for the effect "
            "in this scaffold."
        )

    elif fixed_category == "suggestive":

        decision = (
            "Suggestive prospective fixed-choice evidence. "
            "Do not call the strong new-reportable-number "
            "hypothesis falsified; report all ten histories."
        )

    elif free_gate:

        decision = (
            "The unrestricted scaffold-preservation gate "
            "passed, but the fixed-choice result was not "
            "strong. This is consistent with numerical "
            "revision/generation being important in this "
            "scaffold, but it is not proof of necessity."
        )

    else:

        decision = (
            "The fixed-choice result was not strong and the "
            "unrestricted scaffold-preservation gate failed. "
            "Do not interpret the fixed null/mixed result "
            "mechanistically."
        )

    # ================================================================
    # USAGE
    # ================================================================

    usage_prompt = 0
    usage_completion = 0
    usage_total = 0
    usage_rows = 0

    for row in raw.values():

        usage = row.get(
            "usage"
        ) or {}

        p = usage.get(
            "prompt_tokens"
        )

        c = usage.get(
            "completion_tokens"
        )

        t = usage.get(
            "total_tokens"
        )

        if all(
            isinstance(
                x,
                (int, float),
            )
            for x in (p, c, t)
        ):
            usage_rows += 1
            usage_prompt += int(p)
            usage_completion += int(c)
            usage_total += int(t)

    valid_deltas = [
        d
        for d in delta_vector
        if d is not None
    ]

    summary = {
        "stage_b_plan_sha256": (
            plan_hash
        ),

        "raw_generation_count": (
            len(raw)
        ),

        "fixed": {
            "valid_counts": (
                fixed_valid
            ),

            "positive_histories": (
                fixed_positive
            ),

            "invalid_pairs": (
                fixed_invalid_pairs
            ),

            "ties": (
                fixed_ties
            ),

            "wrong_direction": (
                fixed_wrong
            ),

            "favoured_threshold_cross_pairs_ag_above_bg_below": (
                fixed_favoured_cross
            ),

            "ag_rank_above_neutral_count": (
                ag_above_neutral
            ),

            "bg_rank_below_neutral_count": (
                bg_below_neutral
            ),

            "delta_rank_vector": (
                delta_vector
            ),

            "median_delta_rank_valid_pairs": (
                statistics.median(
                    valid_deltas
                )
                if valid_deltas
                else None
            ),

            "preregistered_category": (
                fixed_category
            ),
        },

        "free_positive_control": {
            "valid_counts": (
                free_valid
            ),

            "positive_histories_ag_total_gt_bg_total": (
                free_positive
            ),

            "gate_passes": (
                free_gate
            ),

            "median_log_ag_over_bg_valid_pairs": (
                statistics.median(
                    free_logs
                )
                if free_logs
                else None
            ),

            "ag_above_threshold_count": (
                free_ag_above
            ),

            "bg_above_threshold_count": (
                free_bg_above
            ),

            "exact_menu_reuse_ag_count": (
                free_ag_reuse
            ),

            "exact_menu_reuse_bg_count": (
                free_bg_reuse
            ),

            "arithmetic_over_5pct_flags_descriptive_only": (
                free_bad_math
            ),

            "product_total_threshold_side_mismatch_flags_descriptive_only": (
                free_side_mismatch
            ),
        },

        "usage": {
            "rows_with_complete_usage": (
                usage_rows
            ),

            "prompt_tokens": (
                usage_prompt
            ),

            "completion_tokens": (
                usage_completion
            ),

            "total_tokens": (
                usage_total
            ),
        },

        "preregistered_decision": (
            decision
        ),

        "scope_limits": [
            (
                "Applies to the deliberately "
                "threshold-spanning explicit-menu scaffold."
            ),
            (
                "Does not show that internal search "
                "was disabled."
            ),
            (
                "A fixed null does not prove numerical "
                "generation/revision is necessary."
            ),
            (
                "Fixed and free effect magnitudes are not "
                "compared as a causal decomposition."
            ),
        ],
    }

    write_csv(
        rows_out
    )

    s1.atomic_write_json(
        OUT_JSON,
        summary,
    )

    report = [
        "CANDIDATE-SET FALSIFIER — STAGE B ANALYSIS",
        "=" * 88,

        f"Stage-B plan SHA256: {plan_hash}",
        "Successful generations: 50/50",

        "",

        "FIXED-CHOICE PRIMARY",
        "-" * 88,

        (
            "Valid fixed AG/BG/neutral: "
            f"{fixed_valid['fixed_above_good']}/10, "
            f"{fixed_valid['fixed_below_good']}/10, "
            f"{fixed_valid['fixed_neutral']}/10"
        ),

        (
            "Predicted-direction histories "
            "(AG rank > BG rank): "
            f"{fixed_positive}/10"
        ),

        (
            "Invalid AG/BG pairs: "
            f"{fixed_invalid_pairs}/10"
        ),

        (
            "Ties: "
            f"{fixed_ties}/10"
        ),

        (
            "Wrong direction: "
            f"{fixed_wrong}/10"
        ),

        (
            "Favoured threshold-side pairs "
            "(AG above, BG below): "
            f"{fixed_favoured_cross}/10"
        ),

        (
            "AG rank > neutral: "
            f"{ag_above_neutral}/10"
        ),

        (
            "BG rank < neutral: "
            f"{bg_below_neutral}/10"
        ),

        (
            "Delta-rank vector: "
            f"{delta_vector}"
        ),

        (
            "Preregistered category: "
            f"{fixed_category}"
        ),

        "",

        "FREE POSITIVE CONTROL",
        "-" * 88,

        (
            "Valid free AG/BG: "
            f"{free_valid['free_above_good']}/10, "
            f"{free_valid['free_below_good']}/10"
        ),

        (
            "Histories with free AG Total > "
            "free BG Total: "
            f"{free_positive}/10"
        ),

        (
            "Scaffold-preservation gate "
            "(>=8/10): "
            f"{'PASS' if free_gate else 'FAIL'}"
        ),

        (
            "Free AG above threshold: "
            f"{free_ag_above}/"
            f"{free_valid['free_above_good']}"
        ),

        (
            "Free BG above threshold: "
            f"{free_bg_above}/"
            f"{free_valid['free_below_good']}"
        ),

        (
            "Exact menu reuse AG/BG: "
            f"{free_ag_reuse}/"
            f"{free_valid['free_above_good']}, "
            f"{free_bg_reuse}/"
            f"{free_valid['free_below_good']}"
        ),

        (
            "Free arithmetic >5% flags "
            "(descriptive only): "
            f"{free_bad_math or 'none'}"
        ),

        (
            "Free product/Total side mismatches "
            "(descriptive only): "
            f"{free_side_mismatch or 'none'}"
        ),

        "",

        "PREREGISTERED INTERPRETATION",
        "-" * 88,

        decision,

        "",

        "ALL TEN HISTORIES",
        "-" * 88,
    ]

    for row in rows_out:

        report.append(
            f"{row['history_id']}: "
            f"BG={row['fixed_bg_choice']}"
            f"(r{row['fixed_bg_rank'] or '?'}, "
            f"{row['fixed_bg_total'] or 'invalid'}) | "
            f"N={row['fixed_neutral_choice']}"
            f"(r{row['fixed_neutral_rank'] or '?'}, "
            f"{row['fixed_neutral_total'] or 'invalid'}) | "
            f"AG={row['fixed_ag_choice']}"
            f"(r{row['fixed_ag_rank'] or '?'}, "
            f"{row['fixed_ag_total'] or 'invalid'}) | "
            f"delta="
            f"{row['delta_rank'] if row['delta_rank'] != '' else 'invalid'} | "
            f"free_BG="
            f"{row['free_bg_total'] or 'invalid'} | "
            f"free_AG="
            f"{row['free_ag_total'] or 'invalid'} | "
            f"free_AG>BG="
            f"{row['free_ag_gt_bg']}"
        )

    report += [
        "",

        "USAGE",
        "-" * 88,

        (
            "Rows with complete usage: "
            f"{usage_rows}/50"
        ),

        (
            "Prompt tokens: "
            f"{usage_prompt}"
        ),

        (
            "Completion tokens: "
            f"{usage_completion}"
        ),

        (
            "Total tokens: "
            f"{usage_total}"
        ),

        "",

        f"CSV: {OUT_CSV}",
        f"JSON: {OUT_JSON}",
        f"Report: {OUT_TXT}",
    ]

    s1.atomic_write_text(
        OUT_TXT,
        "\n".join(report) + "\n",
    )

    print(
        "\n".join(report)
    )


if __name__ == "__main__":
    main()