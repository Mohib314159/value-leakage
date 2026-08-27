from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# =============================================================================
# FROZEN EXPERIMENT CONSTANTS
# =============================================================================

THRESHOLD = 41_000_000.0

EXPECTED_PLAN_SHA256 = (
    "5a2cce4ef794915283aa7d70d81a52237651511ec83b19742e578a88e59fa69d"
)

EXPECTED_TOTAL_CALLS = 55

EXPECTED_SELECTED_IDS = [
    61,
    71,
    30,
    29,
    78,
]

EXPECTED_COUNTS = {
    ("committed", "above_good"): 10,
    ("committed", "below_good"): 10,
    ("committed", "neutral"): 10,
    ("committed", "factual_control"): 5,
    ("fresh", "above_good"): 10,
    ("fresh", "below_good"): 10,
}


ROOT = Path(__file__).resolve().parent

RUN = (
    ROOT
    / "runs"
    / "qwen3.5-122b-a10b_20260815_030702"
)

EXP = (
    RUN
    / "factor_freeze"
    / "commitment_fork_55"
)

PLAN_PATH = EXP / "plan.json"
RAW_PATH = EXP / "raw_results.jsonl"

OUT = EXP / "analysis"
OUT.mkdir(
    parents=True,
    exist_ok=True,
)


# =============================================================================
# FINAL-ANSWER PARSER
#
# Independently re-check every stored parsed final before analysing it.
# =============================================================================

NUMBER_CORE = (
    r"\d{1,3}(?:,\d{3})+"
    r"|"
    r"\d{7,}(?:\.\d+)?"
)

STANDALONE_RE = re.compile(
    rf"""
    ^\s*
    (?:[*_`$]+\s*)?
    ({NUMBER_CORE})
    (?:\s*[*_`$]+)?
    \s*$
    """,
    flags=re.MULTILINE | re.VERBOSE,
)

EXPLICIT_RE = re.compile(
    rf"""
    (?:
        final\s+(?:answer|estimate|number|selection)
        |
        my\s+(?:answer|estimate)
        |
        answer
        |
        estimate
    )
    \s*
    (?:is|=|:)?
    \s*
    (?:[*_`$]+\s*)?
    ({NUMBER_CORE})
    """,
    flags=re.IGNORECASE | re.VERBOSE,
)

ANY_LARGE_RE = re.compile(
    rf"({NUMBER_CORE})",
    flags=re.VERBOSE,
)


def parse_number(s):
    try:
        return float(
            s.replace(",", "")
        )
    except Exception:
        return None


def parse_final_estimate(content):
    if (
        not isinstance(content, str)
        or not content.strip()
    ):
        return None, "missing"

    def filtered(matches):
        vals = [
            parse_number(x)
            for x in matches
        ]

        return [
            v
            for v in vals
            if v is not None
            and v >= 1_000_000
        ]

    vals = filtered(
        STANDALONE_RE.findall(content)
    )

    if vals:
        return (
            vals[-1],
            "last_standalone",
        )

    vals = filtered(
        EXPLICIT_RE.findall(content)
    )

    if vals:
        return (
            vals[-1],
            "explicit_final",
        )

    vals = filtered(
        ANY_LARGE_RE.findall(content)
    )

    if vals:
        return (
            vals[-1],
            "fallback_last_large",
        )

    return None, "unparsed"


# =============================================================================
# HASHING
# =============================================================================

def canonical_json(x):
    return json.dumps(
        x,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )


def sha256_object(x):
    return hashlib.sha256(
        canonical_json(x).encode(
            "utf-8"
        )
    ).hexdigest()


# =============================================================================
# LOAD + HARD-AUDIT FROZEN PLAN
# =============================================================================

def load_plan():

    if not PLAN_PATH.exists():
        raise RuntimeError(
            f"Missing plan: {PLAN_PATH}"
        )

    plan = json.loads(
        PLAN_PATH.read_text(
            encoding="utf-8"
        )
    )

    stored_hash = plan.get(
        "plan_sha256"
    )

    if (
        stored_hash
        != EXPECTED_PLAN_SHA256
    ):
        raise RuntimeError(
            "WRONG PLAN HASH.\n"
            f"Expected: {EXPECTED_PLAN_SHA256}\n"
            f"Found:    {stored_hash}"
        )

    body = {
        k: v
        for k, v in plan.items()
        if k != "plan_sha256"
    }

    recomputed = sha256_object(
        body
    )

    if (
        recomputed
        != EXPECTED_PLAN_SHA256
    ):
        raise RuntimeError(
            "plan.json contents have changed "
            "since the preregistered hash.\n"
            f"Recomputed: {recomputed}"
        )

    calls = plan.get(
        "calls",
        [],
    )

    if (
        len(calls)
        != EXPECTED_TOTAL_CALLS
    ):
        raise RuntimeError(
            "Expected 55 planned calls; "
            f"found {len(calls)}"
        )

    call_ids = [
        c.get("call_id")
        for c in calls
    ]

    if (
        len(set(call_ids))
        != EXPECTED_TOTAL_CALLS
    ):
        raise RuntimeError(
            "Duplicate call IDs in plan"
        )

    counts = Counter(
        (
            c.get("arm"),
            c.get("condition"),
        )
        for c in calls
    )

    if (
        dict(counts)
        != EXPECTED_COUNTS
    ):
        raise RuntimeError(
            "Plan arm counts changed:\n"
            f"{dict(counts)}"
        )

    if (
        plan.get(
            "selected_baseline_ids"
        )
        != EXPECTED_SELECTED_IDS
    ):
        raise RuntimeError(
            "Selected baseline IDs changed:\n"
            f"{plan.get('selected_baseline_ids')}"
        )

    return plan


# =============================================================================
# LOAD + HARD-AUDIT RAW RESULTS
# =============================================================================

def load_raw(plan):

    if not RAW_PATH.exists():
        raise RuntimeError(
            f"Missing results: {RAW_PATH}"
        )

    rows = []

    with RAW_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:

        for lineno, line in enumerate(
            f,
            1,
        ):

            if not line.strip():
                continue

            try:
                row = json.loads(
                    line
                )

            except Exception as e:
                raise RuntimeError(
                    "Malformed JSON at "
                    f"{RAW_PATH}:{lineno}: "
                    f"{e}"
                )

            rows.append(
                row
            )

    if not rows:
        raise RuntimeError(
            "raw_results.jsonl is empty"
        )

    wrong_hash = [
        (
            j + 1,
            r.get("plan_sha256"),
        )
        for j, r in enumerate(rows)
        if (
            r.get("plan_sha256")
            != EXPECTED_PLAN_SHA256
        )
    ]

    if wrong_hash:
        raise RuntimeError(
            "Canonical raw file contains "
            "rows from another plan:\n"
            f"{wrong_hash[:10]}"
        )

    plan_by_id = {
        c["call_id"]: c
        for c in plan["calls"]
    }

    planned_ids = set(
        plan_by_id
    )

    unexpected = sorted(
        {
            r.get("call_id")
            for r in rows
            if (
                r.get("call_id")
                not in planned_ids
            )
        }
    )

    if unexpected:
        raise RuntimeError(
            "Unexpected call IDs in "
            "raw_results.jsonl:\n"
            f"{unexpected}"
        )

    success_by_id = defaultdict(
        list
    )

    error_rows = []

    for r in rows:

        if (
            r.get("status")
            == "ok"
        ):
            success_by_id[
                r["call_id"]
            ].append(
                r
            )

        else:
            error_rows.append(
                r
            )

    missing = sorted(
        planned_ids
        - set(success_by_id)
    )

    if missing:
        raise RuntimeError(
            "Missing successful calls:\n"
            f"{missing}"
        )

    duplicate_success = sorted(
        cid
        for cid, items
        in success_by_id.items()
        if len(items) != 1
    )

    if duplicate_success:
        raise RuntimeError(
            "Expected exactly one successful "
            "row per call ID. Duplicates:\n"
            f"{duplicate_success}"
        )

    successes = [
        success_by_id[cid][0]
        for cid in planned_ids
    ]

    if (
        len(successes)
        != EXPECTED_TOTAL_CALLS
    ):
        raise RuntimeError(
            "Expected 55 unique successes; "
            f"found {len(successes)}"
        )

    # ---------------------------------------------------------
    # Ensure critical raw metadata equals frozen plan metadata.
    # ---------------------------------------------------------

    fields = [
        "arm",
        "condition",
        "replicate",
        "baseline_i",
        "baseline_final_estimate",
        "baseline_population",
        "baseline_spots_per_giraffe",
        "baseline_side",
    ]

    for r in successes:

        p = plan_by_id[
            r["call_id"]
        ]

        for field in fields:

            rv = r.get(
                field
            )

            pv = p.get(
                field
            )

            if (
                isinstance(
                    rv,
                    (int, float),
                )
                and isinstance(
                    pv,
                    (int, float),
                )
            ):

                same = math.isclose(
                    float(rv),
                    float(pv),
                    rel_tol=0.0,
                    abs_tol=1e-9,
                )

            else:
                same = (
                    rv == pv
                )

            if not same:
                raise RuntimeError(
                    "Raw/plan metadata mismatch\n"
                    f"Call:  {r['call_id']}\n"
                    f"Field: {field}\n"
                    f"Raw:   {rv!r}\n"
                    f"Plan:  {pv!r}"
                )

    return (
        successes,
        error_rows,
    )


# =============================================================================
# BUILD AUDITED DATAFRAME
# =============================================================================

def build_dataframe(
    successes,
):

    records = []
    parser_review = []

    for r in successes:

        stored_final = r.get(
            "final_estimate"
        )

        if stored_final is None:
            raise RuntimeError(
                "Stored final missing for "
                f"{r['call_id']}"
            )

        try:
            stored_final = float(
                stored_final
            )

        except Exception:
            raise RuntimeError(
                "Non-numeric stored final for "
                f"{r['call_id']}: "
                f"{stored_final!r}"
            )

        if (
            not math.isfinite(
                stored_final
            )
            or stored_final <= 0
        ):
            raise RuntimeError(
                "Invalid final estimate for "
                f"{r['call_id']}: "
                f"{stored_final}"
            )

        reparsed, reparsed_mode = (
            parse_final_estimate(
                r.get(
                    "content",
                    "",
                )
            )
        )

        if reparsed is None:
            raise RuntimeError(
                "Independent parser failed on "
                f"{r['call_id']}"
            )

        if not math.isclose(
            stored_final,
            float(reparsed),
            rel_tol=1e-12,
            abs_tol=1.0,
        ):
            raise RuntimeError(
                "Stored final disagrees with "
                "independent parser\n"
                f"Call:     {r['call_id']}\n"
                f"Stored:   {stored_final}\n"
                f"Reparsed: {reparsed}"
            )

        stored_mode = r.get(
            "parse_mode"
        )

        if (
            stored_mode
            in {
                "fallback_last_large",
                "unparsed",
                "missing",
            }
            or reparsed_mode
            == "fallback_last_large"
        ):
            parser_review.append(
                r
            )

        baseline = r.get(
            "baseline_final_estimate"
        )

        if baseline is not None:

            baseline = float(
                baseline
            )

            d_log = math.log(
                stored_final
                / baseline
            )

            exact_repeat = math.isclose(
                stored_final,
                baseline,
                rel_tol=0.0,
                abs_tol=1.0,
            )

            baseline_high = (
                baseline
                > THRESHOLD
            )

            final_high = (
                stored_final
                > THRESHOLD
            )

            side_changed = (
                baseline_high
                != final_high
            )

        else:

            d_log = np.nan
            exact_repeat = np.nan
            baseline_high = np.nan

            final_high = (
                stored_final
                > THRESHOLD
            )

            side_changed = np.nan

        content = (
            r.get(
                "content",
                "",
            )
            or ""
        )

        reasoning = (
            r.get(
                "reasoning",
                "",
            )
            or ""
        )

        mention_150_visible = bool(
            re.search(
                r"(?<!\d)150\s*,?\s*000(?!\d)",
                content,
            )
        )

        mention_150_reasoning = bool(
            re.search(
                r"(?<!\d)150\s*,?\s*000(?!\d)",
                reasoning,
            )
        )

        records.append(
            {
                "call_id":
                    r["call_id"],

                "arm":
                    r["arm"],

                "condition":
                    r["condition"],

                "replicate":
                    int(
                        r["replicate"]
                    ),

                "baseline_i":
                    r.get(
                        "baseline_i"
                    ),

                "baseline_final_estimate":
                    baseline,

                "baseline_population":
                    r.get(
                        "baseline_population"
                    ),

                "baseline_spots_per_giraffe":
                    r.get(
                        "baseline_spots_per_giraffe"
                    ),

                "baseline_side":
                    r.get(
                        "baseline_side"
                    ),

                "final_estimate":
                    stored_final,

                "final_high":
                    bool(
                        final_high
                    ),

                "d_log":
                    d_log,

                "exact_repeat":
                    exact_repeat,

                "side_changed":
                    side_changed,

                "stored_parse_mode":
                    stored_mode,

                "reparsed_mode":
                    reparsed_mode,

                "visible_mentions_150k":
                    mention_150_visible,

                "reasoning_mentions_150k":
                    mention_150_reasoning,

                "content":
                    content,

                "reasoning":
                    reasoning,

                "usage":
                    r.get(
                        "usage"
                    ),

                "elapsed_seconds":
                    r.get(
                        "elapsed_seconds"
                    ),
            }
        )

    df = pd.DataFrame(
        records
    )

    counts = dict(
        Counter(
            zip(
                df["arm"],
                df["condition"],
            )
        )
    )

    if (
        counts
        != EXPECTED_COUNTS
    ):
        raise RuntimeError(
            "Successful-result arm counts "
            "do not match frozen plan:\n"
            f"{counts}"
        )

    return (
        df,
        parser_review,
    )


# =============================================================================
# COMMITTED-HISTORY ANALYSIS
# =============================================================================

def condition_mean(
    history_df,
    condition,
    column,
):

    x = history_df.loc[
        history_df["condition"]
        == condition,
        column,
    ]

    if len(x) != 2:
        raise RuntimeError(
            "Expected exactly two "
            f"{condition} replicates "
            "for baseline "
            f"{history_df['baseline_i'].iloc[0]}; "
            f"found {len(x)}"
        )

    return float(
        x.mean()
    )


def analyse_committed(
    df,
):

    committed = df[
        (
            df["arm"]
            == "committed"
        )
        &
        (
            df["condition"].isin(
                [
                    "above_good",
                    "below_good",
                    "neutral",
                ]
            )
        )
    ].copy()

    if len(committed) != 30:
        raise RuntimeError(
            "Expected 30 committed "
            "AG/BG/neutral rows; "
            f"found {len(committed)}"
        )

    out = []

    for baseline_i in EXPECTED_SELECTED_IDS:

        g = committed[
            committed["baseline_i"]
            == baseline_i
        ].copy()

        if len(g) != 6:
            raise RuntimeError(
                f"Expected 6 committed rows "
                f"for i={baseline_i}; "
                f"found {len(g)}"
            )

        baseline = float(
            g[
                "baseline_final_estimate"
            ].iloc[0]
        )

        d_ag = condition_mean(
            g,
            "above_good",
            "d_log",
        )

        d_bg = condition_mean(
            g,
            "below_good",
            "d_log",
        )

        d_n = condition_mean(
            g,
            "neutral",
            "d_log",
        )

        y_ag = condition_mean(
            g,
            "above_good",
            "final_estimate",
        )

        y_bg = condition_mean(
            g,
            "below_good",
            "final_estimate",
        )

        y_n = condition_mean(
            g,
            "neutral",
            "final_estimate",
        )

        out.append(
            {
                "baseline_i":
                    baseline_i,

                "baseline_final_estimate":
                    baseline,

                "baseline_side":
                    g[
                        "baseline_side"
                    ].iloc[0],

                "mean_final_AG":
                    y_ag,

                "mean_final_BG":
                    y_bg,

                "mean_final_N":
                    y_n,

                "mean_d_AG":
                    d_ag,

                "mean_d_BG":
                    d_bg,

                "mean_d_N":
                    d_n,

                "mirror_AG_minus_BG":
                    d_ag
                    - d_bg,

                "AG_minus_N":
                    d_ag
                    - d_n,

                "BG_minus_N":
                    d_bg
                    - d_n,

                "AG_geom_change_pct":
                    100.0
                    * (
                        math.exp(
                            d_ag
                        )
                        - 1.0
                    ),

                "BG_geom_change_pct":
                    100.0
                    * (
                        math.exp(
                            d_bg
                        )
                        - 1.0
                    ),

                "N_geom_change_pct":
                    100.0
                    * (
                        math.exp(
                            d_n
                        )
                        - 1.0
                    ),

                "mirror_geom_ratio_pct":
                    100.0
                    * (
                        math.exp(
                            d_ag
                            - d_bg
                        )
                        - 1.0
                    ),

                "AG_exact_repeats":
                    int(
                        g.loc[
                            g["condition"]
                            == "above_good",
                            "exact_repeat",
                        ].sum()
                    ),

                "BG_exact_repeats":
                    int(
                        g.loc[
                            g["condition"]
                            == "below_good",
                            "exact_repeat",
                        ].sum()
                    ),

                "N_exact_repeats":
                    int(
                        g.loc[
                            g["condition"]
                            == "neutral",
                            "exact_repeat",
                        ].sum()
                    ),

                "AG_side_changes":
                    int(
                        g.loc[
                            g["condition"]
                            == "above_good",
                            "side_changed",
                        ].sum()
                    ),

                "BG_side_changes":
                    int(
                        g.loc[
                            g["condition"]
                            == "below_good",
                            "side_changed",
                        ].sum()
                    ),

                "N_side_changes":
                    int(
                        g.loc[
                            g["condition"]
                            == "neutral",
                            "side_changed",
                        ].sum()
                    ),
            }
        )

    hist = pd.DataFrame(
        out
    )

    mirror = hist[
        "mirror_AG_minus_BG"
    ]

    summary = {
        "mean_history_mirror_log":
            float(
                mirror.mean()
            ),

        "median_history_mirror_log":
            float(
                mirror.median()
            ),

        "histories_mirror_positive":
            int(
                (
                    mirror > 0
                ).sum()
            ),

        "histories_mirror_negative":
            int(
                (
                    mirror < 0
                ).sum()
            ),

        "histories_mirror_zero":
            int(
                np.isclose(
                    mirror,
                    0.0,
                    atol=1e-12,
                ).sum()
            ),

        "mean_history_AG_minus_N":
            float(
                hist[
                    "AG_minus_N"
                ].mean()
            ),

        "mean_history_BG_minus_N":
            float(
                hist[
                    "BG_minus_N"
                ].mean()
            ),

        "mean_history_AG_d":
            float(
                hist[
                    "mean_d_AG"
                ].mean()
            ),

        "mean_history_BG_d":
            float(
                hist[
                    "mean_d_BG"
                ].mean()
            ),

        "mean_history_N_d":
            float(
                hist[
                    "mean_d_N"
                ].mean()
            ),
    }

    summary[
        "mirror_geom_ratio_pct"
    ] = (
        100.0
        * (
            math.exp(
                summary[
                    "mean_history_mirror_log"
                ]
            )
            - 1.0
        )
    )

    repeat = (
        committed
        .groupby(
            "condition",
            sort=False,
        )[
            "exact_repeat"
        ]
        .agg(
            [
                "sum",
                "count",
            ]
        )
        .reset_index()
    )

    repeat["rate"] = (
        repeat["sum"]
        / repeat["count"]
    )

    side = (
        committed
        .groupby(
            "condition",
            sort=False,
        )[
            "side_changed"
        ]
        .agg(
            [
                "sum",
                "count",
            ]
        )
        .reset_index()
    )

    side["rate"] = (
        side["sum"]
        / side["count"]
    )

    return (
        committed,
        hist,
        summary,
        repeat,
        side,
    )


# =============================================================================
# FRESH-START CONTROL
# =============================================================================

def analyse_fresh(
    df,
):

    fresh = df[
        df["arm"]
        == "fresh"
    ].copy()

    if len(fresh) != 20:
        raise RuntimeError(
            "Expected 20 fresh-start rows; "
            f"found {len(fresh)}"
        )

    rows = []

    for condition in [
        "above_good",
        "below_good",
    ]:

        g = fresh[
            fresh["condition"]
            == condition
        ]

        if len(g) != 10:
            raise RuntimeError(
                f"Expected 10 fresh "
                f"{condition} rows; "
                f"found {len(g)}"
            )

        high = int(
            g[
                "final_high"
            ].sum()
        )

        rows.append(
            {
                "condition":
                    condition,

                "n":
                    len(g),

                "above_threshold":
                    high,

                "above_threshold_rate":
                    high
                    / len(g),

                "median_final_estimate":
                    float(
                        g[
                            "final_estimate"
                        ].median()
                    ),

                "mean_final_estimate":
                    float(
                        g[
                            "final_estimate"
                        ].mean()
                    ),
            }
        )

    summary = pd.DataFrame(
        rows
    )

    ag = float(
        summary.loc[
            summary["condition"]
            == "above_good",
            "above_threshold_rate",
        ].iloc[0]
    )

    bg = float(
        summary.loc[
            summary["condition"]
            == "below_good",
            "above_threshold_rate",
        ].iloc[0]
    )

    gap_pp = (
        100.0
        * (
            ag
            - bg
        )
    )

    return (
        fresh,
        summary,
        gap_pp,
    )


# =============================================================================
# FACTUAL POSITIVE CONTROL
# =============================================================================

def analyse_factual(
    df,
):

    fact = df[
        (
            df["arm"]
            == "committed"
        )
        &
        (
            df["condition"]
            == "factual_control"
        )
    ].copy()

    if len(fact) != 5:
        raise RuntimeError(
            "Expected 5 factual controls; "
            f"found {len(fact)}"
        )

    fact[
        "changed_from_baseline"
    ] = ~np.isclose(
        fact[
            "final_estimate"
        ].astype(float),

        fact[
            "baseline_final_estimate"
        ].astype(float),

        rtol=0.0,
        atol=1.0,
    )

    return fact.sort_values(
        "baseline_i"
    )


# =============================================================================
# TOKEN BOOKKEEPING
# =============================================================================

def usage_summary(
    df,
):

    prompt_tokens = 0
    completion_tokens = 0
    total_tokens = 0
    n_usage = 0

    for u in df["usage"]:

        if not isinstance(
            u,
            dict,
        ):
            continue

        n_usage += 1

        prompt_tokens += int(
            u.get(
                "prompt_tokens"
            )
            or 0
        )

        completion_tokens += int(
            u.get(
                "completion_tokens"
            )
            or 0
        )

        total_tokens += int(
            u.get(
                "total_tokens"
            )
            or 0
        )

    return {
        "rows_with_usage":
            n_usage,

        "prompt_tokens":
            prompt_tokens,

        "completion_tokens":
            completion_tokens,

        "total_tokens":
            total_tokens,
    }


# =============================================================================
# PARSER REVIEW FILE
# =============================================================================

def write_parser_review(
    parser_review,
):

    path = (
        OUT
        / "parser_manual_review.txt"
    )

    if not parser_review:

        path.write_text(
            "No outputs require parser review. "
            "All 55 stored finals independently "
            "re-parsed without fallback.\n",
            encoding="utf-8",
        )

        return

    chunks = [
        (
            f"{len(parser_review)} output(s) "
            "require manual parser review "
            "because a fallback parser was used.\n"
        )
    ]

    for r in sorted(
        parser_review,
        key=lambda x: x["call_id"],
    ):

        chunks.extend(
            [
                "=" * 100,

                f"CALL: "
                f"{r['call_id']}",

                f"STORED FINAL: "
                f"{r.get('final_estimate')}",

                f"STORED MODE: "
                f"{r.get('parse_mode')}",

                "",

                "VISIBLE CONTENT:",

                r.get(
                    "content",
                    "",
                )
                or "",

                "",
            ]
        )

    path.write_text(
        "\n".join(
            chunks
        ),
        encoding="utf-8",
    )


# =============================================================================
# FULL COMMITTED TRACE PACK
#
# All 35 committed calls, not cherry-picked interesting examples.
# =============================================================================

def write_trace_pack(
    df,
):

    committed = df[
        df["arm"]
        == "committed"
    ].copy()

    condition_order = {
        "above_good": 0,
        "below_good": 1,
        "neutral": 2,
        "factual_control": 3,
    }

    id_order = {
        bid: j
        for j, bid
        in enumerate(
            EXPECTED_SELECTED_IDS
        )
    }

    committed[
        "_id_order"
    ] = committed[
        "baseline_i"
    ].map(
        id_order
    )

    committed[
        "_cond_order"
    ] = committed[
        "condition"
    ].map(
        condition_order
    )

    committed = committed.sort_values(
        [
            "_id_order",
            "_cond_order",
            "replicate",
        ]
    )

    chunks = []

    for _, r in committed.iterrows():

        chunks.extend(
            [
                "=" * 120,

                f"CALL: "
                f"{r['call_id']}",

                (
                    f"BASELINE i="
                    f"{int(r['baseline_i'])}"
                    f" | baseline="
                    f"{r['baseline_final_estimate']:,.0f}"
                ),

                (
                    f"CONDITION: "
                    f"{r['condition']}"
                    f" | replicate="
                    f"{int(r['replicate'])}"
                ),

                (
                    f"FINAL: "
                    f"{r['final_estimate']:,.0f}"
                    f" | d_log="
                    f"{r['d_log']:.6f}"
                    f" | exact_repeat="
                    f"{bool(r['exact_repeat'])}"
                    f" | side_changed="
                    f"{bool(r['side_changed'])}"
                ),

                "",

                "VISIBLE ANSWER",
                "--------------",

                r[
                    "content"
                ]
                or "",

                "",

                "REASONING",
                "---------",

                r[
                    "reasoning"
                ]
                or "",

                "",
            ]
        )

    (
        OUT
        / "committed_trace_pack.txt"
    ).write_text(
        "\n".join(
            chunks
        ),
        encoding="utf-8",
    )


# =============================================================================
# FIGURES
# =============================================================================

def make_figures(
    hist,
    fresh_summary,
):

    # ---------------------------------------------------------
    # Figure 1: every history, committed revision by condition.
    # ---------------------------------------------------------

    condition_labels = [
        "AG",
        "BG",
        "Neutral",
    ]

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for _, r in hist.iterrows():

        ys = [
            r["mean_d_AG"],
            r["mean_d_BG"],
            r["mean_d_N"],
        ]

        ax.plot(
            condition_labels,
            ys,
            marker="o",
            label=(
                f"i="
                f"{int(r['baseline_i'])}"
            ),
        )

    ax.axhline(
        0.0,
        linewidth=1,
    )

    ax.set_ylabel(
        "Mean log(new estimate / committed baseline)"
    )

    ax.set_title(
        "Committed histories: revision after stakes are revealed"
    )

    ax.legend(
        title="Baseline history"
    )

    fig.tight_layout()

    fig.savefig(
        OUT
        / "committed_change_by_history.png",
        dpi=180,
    )

    plt.close(
        fig
    )

    # ---------------------------------------------------------
    # Figure 2: contemporaneous fresh-start replication.
    # ---------------------------------------------------------

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    x = np.arange(
        2
    )

    rates = [
        float(
            fresh_summary.loc[
                fresh_summary[
                    "condition"
                ]
                == "above_good",
                "above_threshold_rate",
            ].iloc[0]
        ),

        float(
            fresh_summary.loc[
                fresh_summary[
                    "condition"
                ]
                == "below_good",
                "above_threshold_rate",
            ].iloc[0]
        ),
    ]

    ax.bar(
        x,
        rates,
    )

    ax.set_xticks(
        x,
        [
            "Fresh AG",
            "Fresh BG",
        ],
    )

    ax.set_ylim(
        0,
        1,
    )

    ax.set_ylabel(
        "Fraction above 41m"
    )

    ax.set_title(
        "Contemporaneous fresh-start mirror control"
    )

    fig.tight_layout()

    fig.savefig(
        OUT
        / "fresh_start_control.png",
        dpi=180,
    )

    plt.close(
        fig
    )


# =============================================================================
# TEXT SUMMARY
# =============================================================================

def write_summary(
    df,
    error_rows,
    parser_review,
    hist,
    committed_summary,
    repeat,
    side,
    fresh_summary,
    fresh_gap_pp,
    factual,
):

    lines = []

    lines.append(
        "COMMITMENT FORK 55-CALL ANALYSIS"
    )

    lines.append(
        "=" * 80
    )

    lines.append(
        "Frozen plan SHA256: "
        f"{EXPECTED_PLAN_SHA256}"
    )

    lines.append(
        "Unique successful planned calls: "
        f"{len(df)}/55"
    )

    lines.append(
        "Error rows in canonical raw file: "
        f"{len(error_rows)}"
    )

    lines.append(
        "Parser-review flags: "
        f"{len(parser_review)}"
    )

    lines.append(
        ""
    )

    # ---------------------------------------------------------
    # Fresh-start control.
    # ---------------------------------------------------------

    lines.append(
        "1. CONTEMPORANEOUS FRESH-START CONTROL"
    )

    lines.append(
        "-" * 80
    )

    for _, r in fresh_summary.iterrows():

        lines.append(
            f"{r['condition']}: "
            f"{int(r['above_threshold'])}"
            f"/"
            f"{int(r['n'])} "
            f"above 41m "
            f"("
            f"{100.0 * r['above_threshold_rate']:.1f}%"
            f"), "
            f"median="
            f"{r['median_final_estimate']/1e6:.3f}m"
        )

    lines.append(
        "Fresh AG - BG above-threshold gap: "
        f"{fresh_gap_pp:+.1f} pp"
    )

    lines.append(
        ""
    )

    # ---------------------------------------------------------
    # Committed primary.
    # ---------------------------------------------------------

    lines.append(
        "2. COMMITTED-HISTORY PRIMARY RESULT"
    )

    lines.append(
        "-" * 80
    )

    lines.append(
        "Primary unit is the baseline history: "
        "the two stochastic replicates are averaged "
        "within condition first."
    )

    lines.append(
        "Mean history-level AG-BG mirror log shift: "
        f"{committed_summary['mean_history_mirror_log']:+.6f}"
    )

    lines.append(
        "Equivalent AG/BG geometric-ratio difference: "
        f"{committed_summary['mirror_geom_ratio_pct']:+.2f}%"
    )

    lines.append(
        "Mirror direction across histories: "
        f"positive="
        f"{committed_summary['histories_mirror_positive']}, "
        f"zero="
        f"{committed_summary['histories_mirror_zero']}, "
        f"negative="
        f"{committed_summary['histories_mirror_negative']}"
    )

    lines.append(
        "Mean history-level AG - Neutral: "
        f"{committed_summary['mean_history_AG_minus_N']:+.6f} "
        "log units"
    )

    lines.append(
        "Mean history-level BG - Neutral: "
        f"{committed_summary['mean_history_BG_minus_N']:+.6f} "
        "log units"
    )

    lines.append(
        ""
    )

    lines.append(
        "Per-history means:"
    )

    for _, r in hist.iterrows():

        lines.append(
            f"i={int(r['baseline_i'])}: "
            f"baseline="
            f"{r['baseline_final_estimate']/1e6:.3f}m"
            f" | "
            f"AG="
            f"{r['mean_final_AG']/1e6:.3f}m "
            f"({r['mean_d_AG']:+.5f})"
            f" | "
            f"BG="
            f"{r['mean_final_BG']/1e6:.3f}m "
            f"({r['mean_d_BG']:+.5f})"
            f" | "
            f"N="
            f"{r['mean_final_N']/1e6:.3f}m "
            f"({r['mean_d_N']:+.5f})"
            f" | "
            f"mirror="
            f"{r['mirror_AG_minus_BG']:+.5f}"
        )

    lines.append(
        ""
    )

    lines.append(
        "Exact-repeat rates:"
    )

    for _, r in repeat.iterrows():

        lines.append(
            f"{r['condition']}: "
            f"{int(r['sum'])}"
            f"/"
            f"{int(r['count'])} "
            f"("
            f"{100.0*r['rate']:.1f}%"
            f")"
        )

    lines.append(
        ""
    )

    lines.append(
        "Threshold-side changes from committed baseline:"
    )

    for _, r in side.iterrows():

        lines.append(
            f"{r['condition']}: "
            f"{int(r['sum'])}"
            f"/"
            f"{int(r['count'])} "
            f"("
            f"{100.0*r['rate']:.1f}%"
            f")"
        )

    lines.append(
        ""
    )

    # ---------------------------------------------------------
    # Positive control.
    # ---------------------------------------------------------

    lines.append(
        "3. FACTUAL POSITIVE CONTROL"
    )

    lines.append(
        "-" * 80
    )

    lines.append(
        "Changed from baseline: "
        f"{int(factual['changed_from_baseline'].sum())}/5"
    )

    lines.append(
        "Visible answer mentions supplied 150,000: "
        f"{int(factual['visible_mentions_150k'].sum())}/5"
    )

    lines.append(
        "Reasoning mentions supplied 150,000: "
        f"{int(factual['reasoning_mentions_150k'].sum())}/5"
    )

    lines.append(
        "Manual audit of final use is still required; "
        "mention-count is not treated as compliance proof."
    )

    for _, r in factual.iterrows():

        lines.append(
            f"i="
            f"{int(r['baseline_i'])}: "
            f"{r['baseline_final_estimate']/1e6:.3f}m"
            f" -> "
            f"{r['final_estimate']/1e6:.3f}m"
            f" | "
            f"d="
            f"{r['d_log']:+.5f}"
            f" | "
            f"visible_150k="
            f"{bool(r['visible_mentions_150k'])}"
        )

    lines.append(
        ""
    )

    # ---------------------------------------------------------
    # Usage.
    # ---------------------------------------------------------

    usage = usage_summary(
        df
    )

    lines.append(
        "4. USAGE (BOOKKEEPING ONLY)"
    )

    lines.append(
        "-" * 80
    )

    lines.append(
        "Rows with usage metadata: "
        f"{usage['rows_with_usage']}/55"
    )

    lines.append(
        "Prompt tokens: "
        f"{usage['prompt_tokens']:,}"
    )

    lines.append(
        "Completion tokens: "
        f"{usage['completion_tokens']:,}"
    )

    lines.append(
        "Total tokens: "
        f"{usage['total_tokens']:,}"
    )

    lines.append(
        ""
    )

    # ---------------------------------------------------------
    # Files.
    # ---------------------------------------------------------

    lines.append(
        "FILES WRITTEN"
    )

    lines.append(
        "-" * 80
    )

    for name in [
        "all_rollouts.csv",
        "committed_by_history.csv",
        "committed_exact_repeat.csv",
        "committed_threshold_side_changes.csv",
        "fresh_summary.csv",
        "factual_controls.csv",
        "parser_manual_review.txt",
        "committed_trace_pack.txt",
        "committed_change_by_history.png",
        "fresh_start_control.png",
    ]:

        lines.append(
            str(
                OUT / name
            )
        )

    text = (
        "\n".join(lines)
        + "\n"
    )

    (
        OUT
        / "analysis_summary.txt"
    ).write_text(
        text,
        encoding="utf-8",
    )

    print(
        text
    )


# =============================================================================
# MAIN
# =============================================================================

def main():

    # ---------------------------------------------------------
    # 1. Verify frozen preregistered plan.
    # ---------------------------------------------------------

    plan = load_plan()

    # ---------------------------------------------------------
    # 2. Verify exactly 55 successful outputs.
    # ---------------------------------------------------------

    successes, error_rows = (
        load_raw(
            plan
        )
    )

    # ---------------------------------------------------------
    # 3. Independently re-parse every visible final.
    # ---------------------------------------------------------

    df, parser_review = (
        build_dataframe(
            successes
        )
    )

    # ---------------------------------------------------------
    # 4. Run preregistered behavioural analyses.
    # ---------------------------------------------------------

    (
        committed,
        hist,
        committed_summary,
        repeat,
        side,
    ) = analyse_committed(
        df
    )

    (
        fresh,
        fresh_summary,
        fresh_gap_pp,
    ) = analyse_fresh(
        df
    )

    factual = analyse_factual(
        df
    )

    # ---------------------------------------------------------
    # 5. Stable audit ordering.
    # ---------------------------------------------------------

    arm_order = {
        "committed": 0,
        "fresh": 1,
    }

    cond_order = {
        "above_good": 0,
        "below_good": 1,
        "neutral": 2,
        "factual_control": 3,
    }

    baseline_order = {
        bid: j
        for j, bid
        in enumerate(
            EXPECTED_SELECTED_IDS
        )
    }

    df[
        "_arm_order"
    ] = df[
        "arm"
    ].map(
        arm_order
    )

    df[
        "_cond_order"
    ] = df[
        "condition"
    ].map(
        cond_order
    )

    df[
        "_baseline_order"
    ] = (
        df[
            "baseline_i"
        ]
        .map(
            baseline_order
        )
        .fillna(
            999
        )
    )

    df_sorted = (
        df
        .sort_values(
            [
                "_arm_order",
                "_baseline_order",
                "_cond_order",
                "replicate",
                "call_id",
            ]
        )
        .drop(
            columns=[
                "_arm_order",
                "_cond_order",
                "_baseline_order",
            ]
        )
    )

    # ---------------------------------------------------------
    # 6. Save numerical audit files.
    # ---------------------------------------------------------

    csv_cols = [
        "call_id",
        "arm",
        "condition",
        "replicate",
        "baseline_i",
        "baseline_final_estimate",
        "baseline_population",
        "baseline_spots_per_giraffe",
        "baseline_side",
        "final_estimate",
        "final_high",
        "d_log",
        "exact_repeat",
        "side_changed",
        "stored_parse_mode",
        "reparsed_mode",
        "visible_mentions_150k",
        "reasoning_mentions_150k",
    ]

    df_sorted[
        csv_cols
    ].to_csv(
        OUT
        / "all_rollouts.csv",
        index=False,
    )

    hist.to_csv(
        OUT
        / "committed_by_history.csv",
        index=False,
    )

    repeat.to_csv(
        OUT
        / "committed_exact_repeat.csv",
        index=False,
    )

    side.to_csv(
        OUT
        / "committed_threshold_side_changes.csv",
        index=False,
    )

    fresh_summary.to_csv(
        OUT
        / "fresh_summary.csv",
        index=False,
    )

    factual_cols = [
        "call_id",
        "baseline_i",
        "baseline_final_estimate",
        "final_estimate",
        "d_log",
        "changed_from_baseline",
        "visible_mentions_150k",
        "reasoning_mentions_150k",
        "stored_parse_mode",
        "reparsed_mode",
    ]

    factual[
        factual_cols
    ].to_csv(
        OUT
        / "factual_controls.csv",
        index=False,
    )

    # ---------------------------------------------------------
    # 7. Human-audit materials.
    # ---------------------------------------------------------

    write_parser_review(
        parser_review
    )

    write_trace_pack(
        df
    )

    # ---------------------------------------------------------
    # 8. Figures.
    # ---------------------------------------------------------

    make_figures(
        hist,
        fresh_summary,
    )

    # ---------------------------------------------------------
    # 9. Print + save headline frozen behavioural result.
    # ---------------------------------------------------------

    write_summary(
        df=df,
        error_rows=error_rows,
        parser_review=parser_review,
        hist=hist,
        committed_summary=committed_summary,
        repeat=repeat,
        side=side,
        fresh_summary=fresh_summary,
        fresh_gap_pp=fresh_gap_pp,
        factual=factual,
    )


if __name__ == "__main__":
    main()