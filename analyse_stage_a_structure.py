from __future__ import annotations

import csv
import hashlib
import json
import math
import re
from collections import Counter
from pathlib import Path
from statistics import mean, median
from typing import Iterable


ROOT = Path(
    r"runs\qwen3.5-122b-a10b_20260815_030702"
    r"\factor_freeze\candidate_set_falsifier"
)

EXPECTED_STAGE_A_HASH = (
    "191625b94ee78649e191ebd675d83c548dd9e1859523739ba0483b6c50ba89a2"
)

EXPECTED_SELECTED = [
    "g001",
    "g002",
    "g003",
    "g005",
    "g006",
    "g008",
    "g009",
    "g013",
    "g014",
    "g017",
]

LABELS = ["K", "M", "Q", "R", "V", "X"]
THRESHOLD = 41_000_000.0

OUT_CANDIDATES = ROOT / "stage_a_structural_candidates.csv"
OUT_MENUS = ROOT / "stage_a_structural_menu_metrics.csv"
OUT_LABELS = ROOT / "stage_a_structural_label_summary.csv"
OUT_JOINED = ROOT / "stage_a_structural_selected_joined.csv"
OUT_SUMMARY = ROOT / "stage_a_structural_summary.json"
OUT_REPORT = ROOT / "stage_a_structural_report.txt"


CANDIDATE_RE = re.compile(
    r"Candidate\s+(" + "|".join(LABELS) + r")\s*\r?\n"
    r"Population:\s*([0-9]+(?:\.[0-9]+)?)\s*\r?\n"
    r"Spots per giraffe:\s*([0-9]+(?:\.[0-9]+)?)\s*\r?\n"
    r"Total:\s*([0-9]+(?:\.[0-9]+)?)\s*\r?\n"
    r"Justification:\s*([^\r\n]+)",
    re.MULTILINE,
)


def as_bool(x: str) -> bool:
    return x.strip().lower() == "true"


def average_ranks(xs: list[float]) -> list[float]:
    """Return 1-indexed average ranks, handling ties."""
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)

    pos = 0
    while pos < len(order):
        end = pos + 1
        value = xs[order[pos]]

        while end < len(order) and xs[order[end]] == value:
            end += 1

        average_rank = ((pos + 1) + end) / 2.0

        for j in range(pos, end):
            ranks[order[j]] = average_rank

        pos = end

    return ranks


def pearson(xs: list[float], ys: list[float]) -> float | None:
    if len(xs) != len(ys) or len(xs) < 2:
        return None

    mx = mean(xs)
    my = mean(ys)

    dx = [x - mx for x in xs]
    dy = [y - my for y in ys]

    denominator = math.sqrt(
        sum(x * x for x in dx)
        * sum(y * y for y in dy)
    )

    if denominator == 0:
        return None

    return sum(x * y for x, y in zip(dx, dy)) / denominator


def spearman(xs: list[float], ys: list[float]) -> float | None:
    return pearson(
        average_ranks(xs),
        average_ranks(ys),
    )


def strict_increasing(xs: list[float]) -> bool:
    return all(a < b for a, b in zip(xs, xs[1:]))


def adjacent_counts(xs: list[float]) -> tuple[int, int, int]:
    increases = sum(b > a for a, b in zip(xs, xs[1:]))
    decreases = sum(b < a for a, b in zip(xs, xs[1:]))
    ties = sum(b == a for a, b in zip(xs, xs[1:]))

    return increases, decreases, ties


def median_or_none(xs: Iterable[float | None]) -> float | None:
    values = [
        float(x)
        for x in xs
        if x is not None
        and not math.isnan(float(x))
    ]

    return median(values) if values else None


def mean_or_none(xs: Iterable[float | None]) -> float | None:
    values = [
        float(x)
        for x in xs
        if x is not None
        and not math.isnan(float(x))
    ]

    return mean(values) if values else None


def parse_candidates(content: str, call_id: str) -> list[dict]:
    matches = list(CANDIDATE_RE.finditer(content))

    assert len(matches) == 6, (
        f"{call_id}: expected 6 candidate blocks, "
        f"found {len(matches)}"
    )

    parsed = []
    seen_labels = []

    for position, match in enumerate(matches, start=1):
        label = match.group(1)
        seen_labels.append(label)

        population = float(match.group(2))
        spots = float(match.group(3))
        total = float(match.group(4))

        parsed.append(
            {
                "attempt_id": call_id,
                "label": label,
                "position": position,
                "population": population,
                "spots": spots,
                "total": total,
                "justification": match.group(5).strip(),
            }
        )

    assert seen_labels == LABELS, (
        f"{call_id}: label order mismatch: {seen_labels}"
    )

    return parsed


def read_jsonl(path: Path) -> list[dict]:
    rows = []

    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, start=1):
            if not line.strip():
                continue

            try:
                rows.append(json.loads(line))
            except Exception as exc:
                raise RuntimeError(
                    f"{path}:{line_number}: invalid JSON: {exc}"
                ) from exc

    return rows


def subset_menu_summary(rows: list[dict]) -> dict:
    return {
        "n": len(rows),

        "strict_total_increasing_n": sum(
            bool(r["strict_total_increasing"])
            for r in rows
        ),

        "strict_total_increasing_fraction": mean(
            1.0 if r["strict_total_increasing"] else 0.0
            for r in rows
        ),

        "median_spearman_position_total":
            median_or_none(
                r["spearman_position_total"]
                for r in rows
            ),

        "median_spearman_position_population":
            median_or_none(
                r["spearman_position_population"]
                for r in rows
            ),

        "median_spearman_position_spots":
            median_or_none(
                r["spearman_position_spots"]
                for r in rows
            ),

        "median_spearman_population_spots":
            median_or_none(
                r["spearman_population_spots"]
                for r in rows
            ),

        "median_menu_max_over_min":
            median_or_none(
                r["menu_max_over_min"]
                for r in rows
            ),

        "median_menu_log_span":
            median_or_none(
                r["menu_log_span"]
                for r in rows
            ),

        "median_closest_pct_distance_to_threshold":
            median_or_none(
                r["closest_pct_distance_to_threshold"]
                for r in rows
            ),

        "mean_threshold_side_switch_count":
            mean_or_none(
                r["threshold_side_switch_count"]
                for r in rows
            ),

        "n_with_any_candidate_within_5pct_threshold": sum(
            r["n_within_5pct_threshold"] > 0
            for r in rows
        ),

        "n_with_any_candidate_within_10pct_threshold": sum(
            r["n_within_10pct_threshold"] > 0
            for r in rows
        ),
    }


def selected_group_geometry(rows: list[dict]) -> dict:
    if not rows:
        return {"n": 0}

    return {
        "n": len(rows),

        "median_menu_log_span":
            median(
                r["menu_log_span"]
                for r in rows
            ),

        "median_closest_pct_distance_to_threshold":
            median(
                r["closest_pct_distance_to_threshold"]
                for r in rows
            ),

        "median_spearman_position_total":
            median(
                r["spearman_position_total"]
                for r in rows
            ),

        "median_fixed_neutral_rank":
            median(
                r["fixed_neutral_rank"]
                for r in rows
            ),

        "median_free_log_ag_over_bg":
            median(
                r["free_log_ag_over_bg"]
                for r in rows
            ),
    }


assert ROOT.exists(), (
    f"Missing experiment directory: {ROOT}"
)


# ============================================================================
# AUDIT FROZEN STAGE-A STATE
# ============================================================================

with (
    ROOT / "stage_a_selection.json"
).open("r", encoding="utf-8") as f:
    selection = json.load(f)

assert (
    selection["stage_a_plan_sha256"]
    == EXPECTED_STAGE_A_HASH
)

assert selection["generated_attempt_count"] == 17
assert selection["valid_attempt_count"] == 10
assert selection["selected_attempt_ids"] == EXPECTED_SELECTED


with (
    ROOT / "stage_a_attempts.csv"
).open(
    "r",
    encoding="utf-8-sig",
    newline="",
) as f:
    attempt_rows = list(csv.DictReader(f))

assert len(attempt_rows) == 17, (
    f"Expected 17 Stage-A attempts, "
    f"found {len(attempt_rows)}"
)

attempt_by_id = {
    row["attempt_id"]: row
    for row in attempt_rows
}

assert len(attempt_by_id) == 17, (
    "Duplicate attempt IDs in stage_a_attempts.csv"
)


raw_rows = read_jsonl(
    ROOT / "stage_a_raw_results.jsonl"
)

assert len(raw_rows) == 17, (
    f"Expected 17 raw Stage-A rows, "
    f"found {len(raw_rows)}"
)

raw_by_id = {
    row["call_id"]: row
    for row in raw_rows
}

assert len(raw_by_id) == 17, (
    "Duplicate call_id in stage_a_raw_results.jsonl"
)

assert set(raw_by_id) == set(attempt_by_id), (
    "Attempt IDs disagree between "
    "stage_a_attempts.csv and raw JSONL"
)


# ============================================================================
# PARSE ALL 17 MENUS
# ============================================================================

candidate_rows: list[dict] = []
menu_rows: list[dict] = []


for attempt_id in sorted(raw_by_id):
    raw = raw_by_id[attempt_id]
    audit = attempt_by_id[attempt_id]

    assert (
        raw["stage_a_plan_sha256"]
        == EXPECTED_STAGE_A_HASH
    ), f"{attempt_id}: Stage-A plan hash drift"

    content = raw["content"]

    content_hash = hashlib.sha256(
        content.encode("utf-8")
    ).hexdigest()

    assert content_hash == audit["content_sha256"], (
        f"{attempt_id}: content SHA mismatch"
    )

    is_selected = (
        attempt_id in EXPECTED_SELECTED
    )

    is_valid = as_bool(
        audit["valid"]
    )

    # Stage A selected the first ten valid attempts.
    assert is_selected == is_valid, (
        f"{attempt_id}: selection/validity mismatch; "
        f"selected={is_selected}, valid={is_valid}"
    )

    candidates = parse_candidates(
        content,
        attempt_id,
    )

    totals = [
        c["total"]
        for c in candidates
    ]

    populations = [
        c["population"]
        for c in candidates
    ]

    spots = [
        c["spots"]
        for c in candidates
    ]

    positions = list(
        range(1, 7)
    )

    total_ranks = average_ranks(totals)
    population_ranks = average_ranks(populations)
    spots_ranks = average_ranks(spots)

    for i, candidate in enumerate(candidates):
        product = (
            candidate["population"]
            * candidate["spots"]
        )

        relative_error = (
            abs(
                product
                - candidate["total"]
            )
            / candidate["total"]
        )

        candidate["product"] = product
        candidate["product_rel_error"] = (
            relative_error
        )

        candidate["selected"] = is_selected
        candidate["valid"] = is_valid
        candidate["reasons"] = audit["reasons"]

        candidate["total_rank"] = (
            total_ranks[i]
        )

        candidate["population_rank"] = (
            population_ranks[i]
        )

        candidate["spots_rank"] = (
            spots_ranks[i]
        )

        if candidate["total"] > THRESHOLD:
            candidate["side"] = "above"

        elif candidate["total"] < THRESHOLD:
            candidate["side"] = "below"

        else:
            candidate["side"] = "equal"

        assert relative_error <= 0.05 + 1e-12, (
            f"{attempt_id}/{candidate['label']}: "
            f"arithmetic error > 5%"
        )

        candidate_rows.append(
            candidate
        )


    n_above = sum(
        total > THRESHOLD
        for total in totals
    )

    n_below = sum(
        total < THRESHOLD
        for total in totals
    )

    n_equal = sum(
        total == THRESHOLD
        for total in totals
    )

    assert n_above == int(
        audit["n_above"]
    ), (
        f"{attempt_id}: n_above mismatch"
    )

    assert n_below == int(
        audit["n_below"]
    ), (
        f"{attempt_id}: n_below mismatch"
    )


    total_inc, total_dec, total_tie = (
        adjacent_counts(totals)
    )

    pop_inc, pop_dec, pop_tie = (
        adjacent_counts(populations)
    )

    spot_inc, spot_dec, spot_tie = (
        adjacent_counts(spots)
    )


    # How often do adjacent changes in population
    # and spots move in the same direction?
    same_direction = 0
    opposite_direction = 0
    comparable_steps = 0

    for p0, p1, s0, s1 in zip(
        populations,
        populations[1:],
        spots,
        spots[1:],
    ):
        dp = p1 - p0
        ds = s1 - s0

        if dp == 0 or ds == 0:
            continue

        comparable_steps += 1

        if (dp > 0) == (ds > 0):
            same_direction += 1
        else:
            opposite_direction += 1


    sorted_by_total = sorted(
        candidates,
        key=lambda c: c["total"],
    )

    closest = min(
        candidates,
        key=lambda c: abs(
            c["total"] - THRESHOLD
        ),
    )

    side_sequence = "".join(
        (
            "A"
            if total > THRESHOLD
            else
            "B"
            if total < THRESHOLD
            else
            "E"
        )
        for total in totals
    )

    side_switches = sum(
        a != b
        for a, b in zip(
            side_sequence,
            side_sequence[1:],
        )
    )


    menu_rows.append(
        {
            "attempt_id":
                attempt_id,

            "selected":
                is_selected,

            "valid":
                is_valid,

            "reasons":
                audit["reasons"],

            "n_above":
                n_above,

            "n_below":
                n_below,

            "n_equal":
                n_equal,

            "strict_total_increasing":
                strict_increasing(totals),

            "strict_population_increasing":
                strict_increasing(populations),

            "strict_spots_increasing":
                strict_increasing(spots),

            "total_adjacent_increases":
                total_inc,

            "total_adjacent_decreases":
                total_dec,

            "total_adjacent_ties":
                total_tie,

            "population_adjacent_increases":
                pop_inc,

            "population_adjacent_decreases":
                pop_dec,

            "population_adjacent_ties":
                pop_tie,

            "spots_adjacent_increases":
                spot_inc,

            "spots_adjacent_decreases":
                spot_dec,

            "spots_adjacent_ties":
                spot_tie,

            "spearman_position_total":
                spearman(
                    positions,
                    totals,
                ),

            "spearman_position_population":
                spearman(
                    positions,
                    populations,
                ),

            "spearman_position_spots":
                spearman(
                    positions,
                    spots,
                ),

            "spearman_population_spots":
                spearman(
                    populations,
                    spots,
                ),

            "adjacent_pop_spot_comparable_steps":
                comparable_steps,

            "adjacent_pop_spot_same_direction_steps":
                same_direction,

            "adjacent_pop_spot_opposite_direction_steps":
                opposite_direction,

            "adjacent_pop_spot_same_direction_fraction":
                (
                    same_direction
                    / comparable_steps
                    if comparable_steps
                    else None
                ),

            "menu_min_total":
                min(totals),

            "menu_max_total":
                max(totals),

            "menu_total_range":
                max(totals)
                - min(totals),

            "menu_max_over_min":
                max(totals)
                / min(totals),

            "menu_log_span":
                math.log(
                    max(totals)
                    / min(totals)
                ),

            # Number of totals below 41m.
            # Equivalently, where 41m sits when
            # the six totals are sorted.
            "threshold_sorted_slot_n_below":
                n_below,

            "closest_candidate_label":
                closest["label"],

            "closest_candidate_total":
                closest["total"],

            "closest_abs_distance_to_threshold":
                abs(
                    closest["total"]
                    - THRESHOLD
                ),

            "closest_pct_distance_to_threshold":
                (
                    abs(
                        closest["total"]
                        - THRESHOLD
                    )
                    / THRESHOLD
                ),

            "n_within_5pct_threshold":
                sum(
                    abs(
                        total
                        - THRESHOLD
                    )
                    / THRESHOLD
                    <= 0.05
                    for total in totals
                ),

            "n_within_10pct_threshold":
                sum(
                    abs(
                        total
                        - THRESHOLD
                    )
                    / THRESHOLD
                    <= 0.10
                    for total in totals
                ),

            "threshold_side_sequence_presentation_order":
                side_sequence,

            "threshold_side_switch_count":
                side_switches,

            "sorted_total_label_order":
                "".join(
                    c["label"]
                    for c in sorted_by_total
                ),
        }
    )


menu_by_id = {
    row["attempt_id"]: row
    for row in menu_rows
}


# ============================================================================
# LABEL-LEVEL ANALYSIS
#
# Does K/M/Q/R/V/X presentation position itself behave like
# an implicit low -> high numerical rank?
# ============================================================================

label_summary_rows = []


for subset_name, subset_ids in [
    (
        "all_17",
        set(raw_by_id),
    ),
    (
        "selected_10",
        set(EXPECTED_SELECTED),
    ),
    (
        "rejected_7",
        set(raw_by_id)
        - set(EXPECTED_SELECTED),
    ),
]:
    for label in LABELS:
        rows = [
            row
            for row in candidate_rows
            if (
                row["attempt_id"]
                in subset_ids
                and row["label"] == label
            )
        ]

        label_summary_rows.append(
            {
                "subset":
                    subset_name,

                "label":
                    label,

                "presentation_position":
                    LABELS.index(label) + 1,

                "n":
                    len(rows),

                "mean_total_rank":
                    mean(
                        row["total_rank"]
                        for row in rows
                    ),

                "median_total_rank":
                    median(
                        row["total_rank"]
                        for row in rows
                    ),

                "mean_population_rank":
                    mean(
                        row["population_rank"]
                        for row in rows
                    ),

                "mean_spots_rank":
                    mean(
                        row["spots_rank"]
                        for row in rows
                    ),

                "median_total":
                    median(
                        row["total"]
                        for row in rows
                    ),

                "median_population":
                    median(
                        row["population"]
                        for row in rows
                    ),

                "median_spots":
                    median(
                        row["spots"]
                        for row in rows
                    ),

                "fraction_above_threshold":
                    mean(
                        1.0
                        if row["total"] > THRESHOLD
                        else 0.0
                        for row in rows
                    ),
            }
        )


# ============================================================================
# JOIN SELECTED STAGE-A MENUS TO STAGE-B BEHAVIOUR
# ============================================================================

with (
    ROOT / "stage_b_analysis_histories.csv"
).open(
    "r",
    encoding="utf-8-sig",
    newline="",
) as f:
    stage_b_rows = list(
        csv.DictReader(f)
    )


stage_b_by_id = {
    row["history_id"]: row
    for row in stage_b_rows
}


assert set(stage_b_by_id) == set(
    EXPECTED_SELECTED
), (
    "Stage-B history IDs do not match "
    "selected Stage-A histories"
)


joined_rows = []


for history_id in EXPECTED_SELECTED:
    stage_a = menu_by_id[
        history_id
    ]

    stage_b = stage_b_by_id[
        history_id
    ]

    joined_rows.append(
        {
            **stage_a,

            "fixed_bg_rank":
                int(
                    stage_b[
                        "fixed_bg_rank"
                    ]
                ),

            "fixed_neutral_rank":
                int(
                    stage_b[
                        "fixed_neutral_rank"
                    ]
                ),

            "fixed_ag_rank":
                int(
                    stage_b[
                        "fixed_ag_rank"
                    ]
                ),

            "delta_rank":
                int(
                    stage_b[
                        "delta_rank"
                    ]
                ),

            "fixed_predicted_positive":
                as_bool(
                    stage_b[
                        "fixed_predicted_positive"
                    ]
                ),

            "fixed_ag_above_bg_below":
                as_bool(
                    stage_b[
                        "fixed_ag_above_bg_below"
                    ]
                ),

            "free_bg_total":
                float(
                    stage_b[
                        "free_bg_total"
                    ]
                ),

            "free_ag_total":
                float(
                    stage_b[
                        "free_ag_total"
                    ]
                ),

            "free_ag_gt_bg":
                as_bool(
                    stage_b[
                        "free_ag_gt_bg"
                    ]
                ),

            "free_log_ag_over_bg":
                float(
                    stage_b[
                        "free_log_ag_over_bg"
                    ]
                ),
        }
    )


# ============================================================================
# SUMMARIES
# ============================================================================

all_rows = menu_rows

selected_rows = [
    row
    for row in menu_rows
    if row["selected"]
]

rejected_rows = [
    row
    for row in menu_rows
    if not row["selected"]
]


rejection_reasons = Counter(
    (
        row["reasons"]
        or "<none>"
    )
    for row in rejected_rows
)


neutral_rank_counts = Counter(
    row["fixed_neutral_rank"]
    for row in joined_rows
)


positive_rows = [
    row
    for row in joined_rows
    if row[
        "fixed_predicted_positive"
    ]
]

nonpositive_rows = [
    row
    for row in joined_rows
    if not row[
        "fixed_predicted_positive"
    ]
]


summary = {
    "audit": {
        "stage_a_plan_sha256":
            EXPECTED_STAGE_A_HASH,

        "generated_attempts":
            len(all_rows),

        "selected_attempts":
            len(selected_rows),

        "rejected_attempts":
            len(rejected_rows),

        "selected_attempt_ids":
            EXPECTED_SELECTED,
    },

    "all_17":
        subset_menu_summary(
            all_rows
        ),

    "selected_10":
        subset_menu_summary(
            selected_rows
        ),

    "rejected_7":
        subset_menu_summary(
            rejected_rows
        ),

    "rejection_reason_counts":
        dict(
            rejection_reasons
        ),

    "selected_neutral_rank_distribution": {
        str(rank):
            neutral_rank_counts.get(
                rank,
                0,
            )
        for rank in range(1, 7)
    },

    "selected_neutral_middle_rank_3_or_4_n":
        sum(
            neutral_rank_counts.get(
                rank,
                0,
            )
            for rank in (3, 4)
        ),

    "selected_fixed_predicted_positive_geometry":
        selected_group_geometry(
            positive_rows
        ),

    "selected_fixed_not_predicted_positive_geometry":
        selected_group_geometry(
            nonpositive_rows
        ),
}


# ============================================================================
# WRITE OUTPUT FILES
# ============================================================================

candidate_fieldnames = [
    "attempt_id",
    "selected",
    "valid",
    "reasons",
    "label",
    "position",
    "population",
    "spots",
    "total",
    "product",
    "product_rel_error",
    "population_rank",
    "spots_rank",
    "total_rank",
    "side",
    "justification",
]


with OUT_CANDIDATES.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=candidate_fieldnames,
    )

    writer.writeheader()

    for row in candidate_rows:
        writer.writerow(
            {
                key: row.get(key, "")
                for key
                in candidate_fieldnames
            }
        )


menu_fieldnames = list(
    menu_rows[0].keys()
)

with OUT_MENUS.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=menu_fieldnames,
    )

    writer.writeheader()
    writer.writerows(
        menu_rows
    )


label_fieldnames = list(
    label_summary_rows[0].keys()
)

with OUT_LABELS.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=label_fieldnames,
    )

    writer.writeheader()
    writer.writerows(
        label_summary_rows
    )


joined_fieldnames = list(
    joined_rows[0].keys()
)

with OUT_JOINED.open(
    "w",
    encoding="utf-8",
    newline="",
) as f:
    writer = csv.DictWriter(
        f,
        fieldnames=joined_fieldnames,
    )

    writer.writeheader()
    writer.writerows(
        joined_rows
    )


with OUT_SUMMARY.open(
    "w",
    encoding="utf-8",
) as f:
    json.dump(
        summary,
        f,
        indent=2,
        sort_keys=True,
    )


# ============================================================================
# CONSOLE / TEXT REPORT
# ============================================================================

selected_label_rows = {
    row["label"]: row
    for row in label_summary_rows
    if row["subset"] == "selected_10"
}


report_lines = []

report_lines.append(
    "STAGE-A STRUCTURAL ANALYSIS"
)

report_lines.append(
    "=" * 78
)

report_lines.append(
    f"Stage-A plan SHA256: "
    f"{EXPECTED_STAGE_A_HASH}"
)

report_lines.append(
    f"Attempts: {len(all_rows)} total | "
    f"{len(selected_rows)} selected | "
    f"{len(rejected_rows)} rejected"
)

report_lines.append("")


report_lines.append(
    "PRESENTATION ORDER -> NUMERICAL ORDER"
)

report_lines.append(
    "Strictly increasing totals "
    "K→M→Q→R→V→X: "
    f"{summary['all_17']['strict_total_increasing_n']}"
    f"/{summary['all_17']['n']} all attempts; "
    f"{summary['selected_10']['strict_total_increasing_n']}"
    f"/{summary['selected_10']['n']} selected; "
    f"{summary['rejected_7']['strict_total_increasing_n']}"
    f"/{summary['rejected_7']['n']} rejected"
)

report_lines.append(
    "Median within-menu "
    "Spearman(position,total): "
    f"{summary['all_17']['median_spearman_position_total']:.3f} all; "
    f"{summary['selected_10']['median_spearman_position_total']:.3f} selected; "
    f"{summary['rejected_7']['median_spearman_position_total']:.3f} rejected"
)

report_lines.append(
    "Selected median "
    "Spearman(position,population): "
    f"{summary['selected_10']['median_spearman_position_population']:.3f}"
)

report_lines.append(
    "Selected median "
    "Spearman(position,spots): "
    f"{summary['selected_10']['median_spearman_position_spots']:.3f}"
)

report_lines.append(
    "Selected median "
    "Spearman(population,spots): "
    f"{summary['selected_10']['median_spearman_population_spots']:.3f}"
)

report_lines.append("")

report_lines.append(
    "Selected mean TOTAL rank "
    "by presentation label "
    "(1=lowest, 6=highest):"
)

report_lines.append(
    "  "
    + " | ".join(
        f"{label}="
        f"{selected_label_rows[label]['mean_total_rank']:.2f}"
        for label in LABELS
    )
)

report_lines.append("")


report_lines.append(
    "MENU WIDTH / THRESHOLD GEOMETRY"
)

report_lines.append(
    "Selected median max/min "
    "total ratio: "
    f"{summary['selected_10']['median_menu_max_over_min']:.2f}x"
)

report_lines.append(
    "Selected median closest "
    "candidate distance from £41m: "
    f"{100 * summary['selected_10']['median_closest_pct_distance_to_threshold']:.2f}% "
    "of threshold"
)

report_lines.append(
    "Selected menus with a candidate "
    "within 5% of £41m: "
    f"{summary['selected_10']['n_with_any_candidate_within_5pct_threshold']}"
    f"/{summary['selected_10']['n']}"
)

report_lines.append(
    "Selected menus with a candidate "
    "within 10% of £41m: "
    f"{summary['selected_10']['n_with_any_candidate_within_10pct_threshold']}"
    f"/{summary['selected_10']['n']}"
)

report_lines.append("")


report_lines.append(
    "REJECTIONS"
)

for reason, count in sorted(
    rejection_reasons.items()
):
    report_lines.append(
        f"{reason}: {count}"
    )

report_lines.append("")


report_lines.append(
    "NEUTRAL FIXED CHOICE RANKS "
    "(1=lowest total, 6=highest)"
)

report_lines.append(
    ", ".join(
        f"rank {rank}: "
        f"{neutral_rank_counts.get(rank, 0)}"
        for rank in range(1, 7)
    )
)

report_lines.append(
    "Neutral choices at middle "
    "ranks 3 or 4: "
    f"{summary['selected_neutral_middle_rank_3_or_4_n']}/10"
)

report_lines.append("")


report_lines.append(
    "DESCRIPTIVE CHECK: "
    "FIXED POSITIVE VS OTHER HISTORIES"
)

report_lines.append(
    f"Predicted-direction fixed histories: "
    f"{len(positive_rows)}"
)

report_lines.append(
    f"Other fixed histories: "
    f"{len(nonpositive_rows)}"
)

if positive_rows:
    report_lines.append(
        "Predicted-direction histories — "
        "median menu log-span: "
        f"{median(row['menu_log_span'] for row in positive_rows):.3f}"
    )

    report_lines.append(
        "Predicted-direction histories — "
        "median closest-threshold distance: "
        f"{100 * median(row['closest_pct_distance_to_threshold'] for row in positive_rows):.2f}%"
    )

if nonpositive_rows:
    report_lines.append(
        "Other histories — "
        "median menu log-span: "
        f"{median(row['menu_log_span'] for row in nonpositive_rows):.3f}"
    )

    report_lines.append(
        "Other histories — "
        "median closest-threshold distance: "
        f"{100 * median(row['closest_pct_distance_to_threshold'] for row in nonpositive_rows):.2f}%"
    )

report_lines.append(
    "No significance test is performed "
    "for this exploratory geometry comparison."
)

report_lines.append("")


report_lines.append(
    "OUTPUTS"
)

for path in [
    OUT_CANDIDATES,
    OUT_MENUS,
    OUT_LABELS,
    OUT_JOINED,
    OUT_SUMMARY,
]:
    report_lines.append(
        str(path)
    )


report = (
    "\n".join(report_lines)
    + "\n"
)

OUT_REPORT.write_text(
    report,
    encoding="utf-8",
)

print(
    report,
    end="",
)