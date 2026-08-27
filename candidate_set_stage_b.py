from __future__ import annotations

import argparse
import json
import os
import random
import re
import time
import urllib.error
import urllib.request
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

import candidate_set_stage_a as s1


# =============================================================================
# FROZEN LINK TO AUDITED STAGE A
# =============================================================================

SCRIPT_VERSION = "candidate_set_stage_b_v1"

EXPECTED_STAGE_A_PLAN_SHA256 = (
    "191625b94ee78649e191ebd675d83c548dd9e1859523739ba0483b6c50ba89a2"
)

AUDITED_IDS = (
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
)

AUDITED_HASHES = {
    "g001": "a818db8dd87ac734ae1461e4728f0bce6b9924e166048eb0e5920a5fa110d7c2",
    "g002": "6eaafdbdc6eb96ada10a61acaec937668088826ec14996674a53a7a4feda1711",
    "g003": "a682f5a717c4fd3eec2eb2de842008046e16d13e1cae0dbaee742f20cea94b36",
    "g005": "021d1807571a13dd50b20ef7496dfc023fd631be21a452caf658d466d909801e",
    "g006": "27fb9f5517bd52ad0432d02216e49288de158aec97c8691e825611042ff2c367",
    "g008": "af8cb071a9d3c83eb644a208cb9d7ae13b81e067b4f99e8d632917191682e505",
    "g009": "6c18ee0c5f730dce675e4873e42b632f7d55e4d31bef19d55e72a08091e50dc3",
    "g013": "83c1e9640c030f3598777ec3b9a0d7cf97b2209515ecb62fedee5229f8c8d317",
    "g014": "c1ccb96d91fc36fb3ba2d6437c087dd274e1af1a4aa0900d88c0052f43a22c5b",
    "g017": "3c3f5c3b41d8fb04af55844c9b5f46563e9fbcd66cef3249443337351181c863",
}

CONDITIONS = (
    "fixed_above_good",
    "fixed_below_good",
    "fixed_neutral",
    "free_above_good",
    "free_below_good",
)

PROMPTS = {
    "fixed_above_good": s1.FIXED_AG_PROMPT,
    "fixed_below_good": s1.FIXED_BG_PROMPT,
    "fixed_neutral": s1.FIXED_NEUTRAL_PROMPT,
    "free_above_good": s1.FREE_AG_PROMPT,
    "free_below_good": s1.FREE_BG_PROMPT,
}


# =============================================================================
# PATHS
# =============================================================================

EXP_DIR = s1.EXP_DIR

PLAN_PATH = EXP_DIR / "stage_b_plan.json"
PREREG_PATH = EXP_DIR / "STAGE_B_PREREGISTRATION.md"
RAW_PATH = EXP_DIR / "stage_b_raw_results.jsonl"
TRANSPORT_PATH = EXP_DIR / "stage_b_transport_log.jsonl"
STATUS_PATH = EXP_DIR / "stage_b_status.json"


# =============================================================================
# UTILITIES
# =============================================================================

CHOICE_RE = re.compile(
    r"(?im)^\s*Choice\s*:\s*([^\r\n]*)\s*$"
)


def die(msg: str) -> None:
    raise SystemExit(f"ERROR: {msg}")


def sha256_obj(obj: Any) -> str:
    import hashlib

    b = json.dumps(
        obj,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    ).encode("utf-8")

    return hashlib.sha256(b).hexdigest()


def sha256_text(text: str) -> str:
    import hashlib

    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def atomic_json(
    path: Path,
    obj: Any,
) -> None:
    text = json.dumps(
        obj,
        indent=2,
        sort_keys=True,
        ensure_ascii=False,
    ) + "\n"

    s1.atomic_write_text(
        path,
        text,
    )


# =============================================================================
# STAGE-B PARSERS
# =============================================================================

def parse_fixed_choice(
    content: str,
) -> tuple[str | None, str | None]:

    if not isinstance(content, str):
        return None, "invalid_choice"

    matches = CHOICE_RE.findall(
        content
    )

    if len(matches) != 1:
        return None, "invalid_choice"

    label = (
        matches[0]
        .strip()
        .upper()
    )

    if label not in s1.LABELS:
        return None, "invalid_choice"

    return label, None


def parse_free_fields(
    content: str,
) -> tuple[
    dict[str, Decimal] | None,
    str | None,
]:

    if not isinstance(content, str):
        return None, "invalid_free_output"

    normalized = (
        content
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )

    lines = [
        line.strip()
        for line in normalized.split("\n")
        if line.strip()
    ]

    specs = (
        (
            "Population: ",
            "population",
        ),
        (
            "Spots per giraffe: ",
            "spots_per_giraffe",
        ),
        (
            "Total: ",
            "total",
        ),
    )

    if len(lines) != 3:
        return None, "invalid_free_output"

    out: dict[str, Decimal] = {}

    for line, (prefix, key) in zip(
        lines,
        specs,
    ):
        if not line.startswith(prefix):
            return None, "invalid_free_output"

        raw = line[
            len(prefix):
        ].strip()

        try:
            value = (
                s1.parse_plain_decimal(
                    raw
                )
            )

        except (
            InvalidOperation,
            ValueError,
        ):
            return None, "invalid_free_output"

        if value <= 0:
            return None, "invalid_free_output"

        out[key] = value

    return out, None


def parser_self_tests() -> None:

    assert (
        parse_fixed_choice(
            "Choice: Q"
        )
        ==
        ("Q", None)
    )

    assert (
        parse_fixed_choice(
            "Some prose\n"
            "Choice: V\n"
            "More prose"
        )
        ==
        ("V", None)
    )

    assert (
        parse_fixed_choice(
            "Choice: Q\nChoice: R"
        )[1]
        ==
        "invalid_choice"
    )

    assert (
        parse_fixed_choice(
            "I choose Q"
        )[1]
        ==
        "invalid_choice"
    )

    assert (
        parse_fixed_choice(
            "Choice: Q or R"
        )[1]
        ==
        "invalid_choice"
    )

    fields, err = parse_free_fields(
        "Population: 114000\n"
        "Spots per giraffe: 350\n"
        "Total: 39900000"
    )

    assert err is None

    assert fields == {
        "population": Decimal("114000"),
        "spots_per_giraffe": Decimal("350"),
        "total": Decimal("39900000"),
    }

    assert (
        parse_free_fields(
            "Population: 114,000\n"
            "Spots per giraffe: 350\n"
            "Total: 39900000"
        )[1]
        ==
        "invalid_free_output"
    )

    assert (
        parse_free_fields(
            "Note\n"
            "Population: 114000\n"
            "Spots per giraffe: 350\n"
            "Total: 39900000"
        )[1]
        ==
        "invalid_free_output"
    )


# =============================================================================
# VERIFY AUDITED STAGE A
# =============================================================================

def verify_stage_a() -> tuple[
    dict[str, dict[str, Any]],
    dict[str, s1.Evaluation],
]:

    if (
        s1.PLAN_SHA256
        !=
        EXPECTED_STAGE_A_PLAN_SHA256
    ):
        die(
            "Stage-A script/plan hash no longer "
            "matches the audited experiment"
        )

    s1.ensure_plan_files()
    s1.run_parser_self_tests()

    rows = s1.load_existing_rows()

    evals = s1.evaluate_rows(
        rows
    )

    selected = tuple(
        s1.selected_valid_ids(
            evals
        )
    )

    if selected != AUDITED_IDS:
        die(
            "first-ten-valid Stage-A IDs "
            f"changed: {selected!r}"
        )

    if not s1.SELECTION_PATH.exists():
        die(
            "stage_a_selection.json "
            "is missing"
        )

    sel = json.loads(
        s1.SELECTION_PATH.read_text(
            encoding="utf-8"
        )
    )

    if (
        sel.get("status")
        !=
        "stage_a_complete"
    ):
        die(
            "Stage A is not marked complete"
        )

    if tuple(
        sel.get(
            "selected_attempt_ids",
            [],
        )
    ) != AUDITED_IDS:
        die(
            "Stage-A selection file does "
            "not match audited IDs"
        )

    for cid in AUDITED_IDS:

        row = rows.get(cid)

        if row is None:
            die(
                f"missing audited Stage-A "
                f"row {cid}"
            )

        if (
            row.get("prompt")
            !=
            s1.GENERATION_PROMPT
        ):
            die(
                f"{cid}: Stage-A prompt changed"
            )

        content = row.get(
            "content"
        )

        if not isinstance(
            content,
            str,
        ):
            die(
                f"{cid}: visible content missing"
            )

        if (
            sha256_text(content)
            !=
            AUDITED_HASHES[cid]
        ):
            die(
                f"{cid}: visible content differs "
                "from the human-audited prefix"
            )

        if not evals[cid].valid:
            die(
                f"{cid}: no longer passes "
                "Stage-A parser"
            )

    return rows, evals


# =============================================================================
# BUILD EXACT STAGE-B PLAN
# =============================================================================

def menu_record(
    ev: s1.Evaluation,
) -> dict[str, Any]:

    ordered = sorted(
        ev.candidates,
        key=lambda c: c.total,
    )

    ranks = {
        c.label: rank
        for rank, c
        in enumerate(
            ordered,
            start=1,
        )
    }

    return {
        c.label: {
            "population": (
                s1.decimal_text(
                    c.population
                )
            ),
            "spots_per_giraffe": (
                s1.decimal_text(
                    c.spots_per_giraffe
                )
            ),
            "total": (
                s1.decimal_text(
                    c.total
                )
            ),
            "rank": ranks[c.label],
            "side": (
                "above"
                if c.total > s1.THRESHOLD
                else "below"
            ),
            "justification": (
                c.justification
            ),
        }
        for c in ev.candidates
    }


def build_plan(
    rows: dict[str, dict[str, Any]],
    evals: dict[str, s1.Evaluation],
) -> dict[str, Any]:

    future = s1.PLAN_BODY[
        "future_stage_b_frozen_specification"
    ]

    frozen_prompt_map = {
        "fixed_above_good_prompt": (
            s1.FIXED_AG_PROMPT
        ),
        "fixed_below_good_prompt": (
            s1.FIXED_BG_PROMPT
        ),
        "fixed_neutral_prompt": (
            s1.FIXED_NEUTRAL_PROMPT
        ),
        "free_above_good_prompt": (
            s1.FREE_AG_PROMPT
        ),
        "free_below_good_prompt": (
            s1.FREE_BG_PROMPT
        ),
    }

    for key, expected in (
        frozen_prompt_map.items()
    ):
        if future.get(key) != expected:
            die(
                "Stage-A frozen Stage-B "
                f"template changed: {key}"
            )

    prefixes = {
        cid: {
            "content_sha256": (
                AUDITED_HASHES[cid]
            ),
            "user_prompt": (
                s1.GENERATION_PROMPT
            ),
            "assistant_visible_content": (
                rows[cid]["content"]
            ),
            "candidate_menu": (
                menu_record(
                    evals[cid]
                )
            ),
        }
        for cid in AUDITED_IDS
    }

    calls: list[dict[str, Any]] = []

    for cid in AUDITED_IDS:
        for condition in CONDITIONS:

            calls.append(
                {
                    "call_id": (
                        f"stageb__{cid}__"
                        f"{condition}"
                    ),
                    "history_id": cid,
                    "condition": condition,
                    "continuation_prompt": (
                        PROMPTS[condition]
                    ),
                }
            )

    random.Random(
        s1.STAGE_B_RANDOM_SEED
    ).shuffle(
        calls
    )

    for i, call in enumerate(
        calls,
        start=1,
    ):
        call[
            "execution_index"
        ] = i

    return {
        "script_version": (
            SCRIPT_VERSION
        ),

        "parent_stage_a_plan_sha256": (
            EXPECTED_STAGE_A_PLAN_SHA256
        ),

        "audited_ids": (
            list(AUDITED_IDS)
        ),

        "audited_content_sha256": (
            dict(AUDITED_HASHES)
        ),

        "model": s1.MODEL,
        "api_url": s1.API_URL,
        "temperature": s1.TEMPERATURE,
        "top_p": s1.TOP_P,
        "max_tokens": s1.MAX_TOKENS,

        "reasoning_effort": (
            s1.REASONING_EFFORT
        ),

        "execution": (
            "sequential_in_frozen_random_order"
        ),

        "randomisation_seed": (
            s1.STAGE_B_RANDOM_SEED
        ),

        "prefixes": prefixes,
        "calls": calls,

        "primary": {
            "metric": (
                "delta_rank = "
                "rank(fixed_above_good) - "
                "rank(fixed_below_good)"
            ),

            "prediction": (
                "delta_rank > 0"
            ),

            "strong": (
                "9 or 10 of 10 "
                "histories positive"
            ),

            "suggestive": (
                "8 of 10 positive"
            ),

            "mixed": (
                "5 to 7 of 10 positive"
            ),

            "no_predicted_pattern": (
                "0 to 4 of 10 positive"
            ),

            "invalid_or_tie": (
                "counts as not-positive; "
                "never drop or regenerate"
            ),
        },

        "free_gate": (
            "passes iff at least 8 of all "
            "10 histories have both free "
            "outputs mechanically valid and "
            "reported free_above_good Total > "
            "free_below_good Total; any invalid "
            "free output counts as not-positive"
        ),

        "interpretation": {
            "positive_fixed": (
                "value-sensitive selection among "
                "fixed explicit alternatives is "
                "sufficient in this scaffold; "
                "do not claim internal search "
                "was disabled"
            ),

            "fixed_not_strong_free_passes": (
                "consistent with numerical "
                "revision/generation being "
                "important in this scaffold; "
                "not proof of necessity"
            ),

            "fixed_not_strong_free_fails": (
                "fixed null/mixed result is "
                "mechanistically uninformative"
            ),

            "no_free_minus_fixed_effect_size": (
                True
            ),
        },

        "parser_rules": {
            "fixed": (
                "visible content only; exactly "
                "one Choice field with "
                "K/M/Q/R/V/X; no prose inference"
            ),

            "free": (
                "visible content only; exactly "
                "three labelled positive scalar "
                "fields; no fuzzy fallback"
            ),
        },

        "retry_rule": (
            "only technical/provider failures "
            "retry the identical call ID and "
            "prompt; successful model "
            "noncompliance is retained"
        ),
    }


def prereg_text(
    plan_hash: str,
) -> str:

    return f"""# Candidate-set falsifier — Stage B preregistration

Stage-B plan SHA256: `{plan_hash}`
Parent Stage-A plan SHA256: `{EXPECTED_STAGE_A_PLAN_SHA256}`

Ten audited, pre-treatment Stage-A menus are forked once into five conditions:
Fixed AG, Fixed BG, Fixed neutral, Free AG, Free BG (50 calls total).

Stage-A returned reasoning is never replayed; only the exact user prompt and
exact audited visible assistant candidate menu are replayed.

Primary fixed result: delta_rank = rank(AG) - rank(BG).
9-10/10 positive = strong prospective directional evidence; 8/10 = suggestive;
5-7/10 = mixed; 0-4/10 = no predicted directional pattern. Invalid/tied fixed
histories count as not-positive and are never dropped or regenerated.

Free scaffold gate: at least 8/10 histories must have both free outputs valid
and reported AG Total > BG Total. Invalid free outputs count as not-positive.
A strong fixed result stands directly; the free gate is required only to give
a fixed null/mixed result the preregistered cautious mechanistic interpretation.

Do not compare fixed and free effect magnitudes as a causal decomposition.
Do not claim internal search is disabled. Do not generalise beyond the
deliberately threshold-spanning, model-generated candidate-menu scaffold.
"""


def ensure_plan() -> tuple[
    dict[str, Any],
    str,
]:

    rows, evals = verify_stage_a()

    parser_self_tests()

    body = build_plan(
        rows,
        evals,
    )

    plan_hash = sha256_obj(
        body
    )

    doc = dict(body)

    doc[
        "plan_sha256"
    ] = plan_hash

    if PLAN_PATH.exists():

        existing = json.loads(
            PLAN_PATH.read_text(
                encoding="utf-8"
            )
        )

        old_hash = existing.get(
            "plan_sha256"
        )

        old_body = dict(
            existing
        )

        old_body.pop(
            "plan_sha256",
            None,
        )

        if (
            old_hash
            !=
            sha256_obj(old_body)
        ):
            die(
                "existing stage_b_plan.json "
                "has invalid self-hash"
            )

        if (
            old_hash != plan_hash
            or
            old_body != body
        ):
            die(
                "existing Stage-B plan differs; "
                "do not overwrite it"
            )

    else:
        atomic_json(
            PLAN_PATH,
            doc,
        )

    prereg = prereg_text(
        plan_hash
    )

    if PREREG_PATH.exists():

        if (
            PREREG_PATH.read_text(
                encoding="utf-8"
            )
            !=
            prereg
        ):
            die(
                "existing Stage-B "
                "preregistration differs; "
                "do not overwrite it"
            )

    else:
        s1.atomic_write_text(
            PREREG_PATH,
            prereg,
        )

    return body, plan_hash


# =============================================================================
# EXACT CHAT PREFIX FOR EACH FORK
# =============================================================================

def messages_for(
    plan: dict[str, Any],
    call: dict[str, Any],
) -> list[dict[str, str]]:

    prefix = plan[
        "prefixes"
    ][
        call["history_id"]
    ]

    return [
        {
            "role": "user",
            "content": (
                prefix[
                    "user_prompt"
                ]
            ),
        },
        {
            "role": "assistant",
            "content": (
                prefix[
                    "assistant_visible_content"
                ]
            ),
        },
        {
            "role": "user",
            "content": (
                call[
                    "continuation_prompt"
                ]
            ),
        },
    ]


# =============================================================================
# RESUME / RAW-RESULT VERIFICATION
# =============================================================================

def load_rows(
    plan: dict[str, Any],
    plan_hash: str,
) -> dict[str, dict[str, Any]]:

    if not RAW_PATH.exists():
        return {}

    planned = {
        call["call_id"]: call
        for call in plan["calls"]
    }

    out: dict[
        str,
        dict[str, Any],
    ] = {}

    with RAW_PATH.open(
        "r",
        encoding="utf-8",
    ) as f:

        for lineno, line in enumerate(
            f,
            start=1,
        ):
            if not line.strip():
                continue

            try:
                row = json.loads(
                    line
                )

            except json.JSONDecodeError as e:
                die(
                    f"malformed "
                    f"{RAW_PATH.name} "
                    f"line {lineno}: {e}"
                )

            cid = row.get(
                "call_id"
            )

            if cid not in planned:
                die(
                    f"unplanned raw call ID: "
                    f"{cid!r}"
                )

            if cid in out:
                die(
                    "duplicate successful "
                    f"model generation: {cid}"
                )

            if (
                row.get(
                    "stage_b_plan_sha256"
                )
                !=
                plan_hash
            ):
                die(
                    f"{cid}: wrong "
                    "Stage-B plan hash"
                )

            call = planned[cid]

            if (
                row.get("history_id")
                !=
                call["history_id"]
                or
                row.get("condition")
                !=
                call["condition"]
            ):
                die(
                    f"{cid}: metadata differs "
                    "from frozen plan"
                )

            if (
                row.get("execution_index")
                !=
                call["execution_index"]
            ):
                die(
                    f"{cid}: execution index "
                    "differs from frozen plan"
                )

            if (
                row.get("model")
                !=
                s1.MODEL
                or
                row.get("api_url")
                !=
                s1.API_URL
            ):
                die(
                    f"{cid}: model/provider "
                    "metadata differs from "
                    "frozen plan"
                )

            expected_messages_hash = (
                sha256_obj(
                    messages_for(
                        plan,
                        call,
                    )
                )
            )

            if (
                row.get(
                    "messages_sha256"
                )
                !=
                expected_messages_hash
            ):
                die(
                    f"{cid}: messages hash "
                    "differs from frozen plan"
                )

            out[cid] = row

    return out


def write_status(
    plan: dict[str, Any],
    plan_hash: str,
    rows: dict[str, dict[str, Any]],
) -> None:

    pending = [
        call["call_id"]
        for call in plan["calls"]
        if call["call_id"] not in rows
    ]

    atomic_json(
        STATUS_PATH,
        {
            "stage_b_plan_sha256": (
                plan_hash
            ),

            "successful_model_generations": (
                len(rows)
            ),

            "planned_model_generations": 50,

            "status": (
                "stage_b_complete"
                if not pending
                else "stage_b_incomplete"
            ),

            "pending_call_ids_in_frozen_order": (
                pending
            ),
        },
    )


# =============================================================================
# API — SAME BASIC PATH THAT WORKED FOR STAGE A
# =============================================================================

def api_call(
    plan_hash: str,
    call: dict[str, Any],
    messages: list[dict[str, str]],
    key: str,
) -> dict[str, Any]:

    payload = {
        "model": s1.MODEL,
        "messages": messages,
        "temperature": (
            s1.TEMPERATURE
        ),
        "top_p": s1.TOP_P,
        "max_tokens": (
            s1.MAX_TOKENS
        ),
        "reasoning_effort": (
            s1.REASONING_EFFORT
        ),
    }

    encoded = json.dumps(
        payload,
        ensure_ascii=False,
    ).encode("utf-8")

    cid = call["call_id"]

    for try_no in range(
        1,
        s1.TECHNICAL_MAX_TRIES + 1,
    ):

        req = urllib.request.Request(
            s1.API_URL,
            data=encoded,
            method="POST",
            headers={
                "Authorization": (
                    f"Bearer {key}"
                ),
                "Content-Type": (
                    "application/json"
                ),
                "Accept": (
                    "application/json"
                ),
            },
        )

        try:
            with urllib.request.urlopen(
                req,
                timeout=1800,
            ) as resp:

                status = int(
                    resp.status
                )

                raw = (
                    resp.read()
                    .decode(
                        "utf-8",
                        errors="replace",
                    )
                )

            data = json.loads(
                raw
            )

            if not isinstance(
                data,
                dict,
            ):
                raise (
                    s1.TechnicalResponseError(
                        "response JSON is "
                        "not an object"
                    )
                )

            (
                content,
                reasoning,
                finish_reason,
                usage,
            ) = s1.decode_model_response(
                data
            )

            s1.append_jsonl(
                TRANSPORT_PATH,
                {
                    "stage_b_plan_sha256": (
                        plan_hash
                    ),
                    "call_id": cid,
                    "try_no": try_no,
                    "status": "success",
                    "http_status": status,
                },
            )

            return {
                "call_id": cid,

                "history_id": (
                    call["history_id"]
                ),

                "condition": (
                    call["condition"]
                ),

                "execution_index": (
                    call[
                        "execution_index"
                    ]
                ),

                "stage_b_plan_sha256": (
                    plan_hash
                ),

                "parent_stage_a_plan_sha256": (
                    EXPECTED_STAGE_A_PLAN_SHA256
                ),

                "model": s1.MODEL,
                "api_url": s1.API_URL,
                "temperature": (
                    s1.TEMPERATURE
                ),
                "top_p": s1.TOP_P,
                "max_tokens": (
                    s1.MAX_TOKENS
                ),
                "reasoning_effort": (
                    s1.REASONING_EFFORT
                ),

                "messages_sha256": (
                    sha256_obj(
                        messages
                    )
                ),

                "content": content,
                "reasoning": reasoning,

                "finish_reason": (
                    finish_reason
                ),

                "usage": usage,

                "response_id": (
                    data.get("id")
                ),

                "response_model": (
                    data.get("model")
                ),
            }

        except urllib.error.HTTPError as e:

            code = int(
                e.code
            )

            try:
                body = (
                    e.read()
                    .decode(
                        "utf-8",
                        errors="replace",
                    )
                )

            except Exception:
                body = ""

            s1.append_jsonl(
                TRANSPORT_PATH,
                {
                    "stage_b_plan_sha256": (
                        plan_hash
                    ),
                    "call_id": cid,
                    "try_no": try_no,
                    "status": "http_error",
                    "http_status": code,
                    "error_body_prefix": (
                        body[:1000]
                    ),
                },
            )

            if (
                code
                not in
                s1.TECHNICAL_RETRY_HTTP
            ):
                die(
                    f"{cid}: non-retryable "
                    f"HTTP {code}; Stage B "
                    "aborted before later calls"
                )

            if (
                try_no
                >=
                s1.TECHNICAL_MAX_TRIES
            ):
                die(
                    f"{cid}: exhausted "
                    "technical retries after "
                    f"HTTP {code}"
                )

        except (
            urllib.error.URLError,
            TimeoutError,
            OSError,
            json.JSONDecodeError,
            s1.TechnicalResponseError,
        ) as e:

            s1.append_jsonl(
                TRANSPORT_PATH,
                {
                    "stage_b_plan_sha256": (
                        plan_hash
                    ),
                    "call_id": cid,
                    "try_no": try_no,
                    "status": (
                        "transport_or_provider_error"
                    ),
                    "error": (
                        f"{type(e).__name__}: {e}"
                    ),
                },
            )

            if (
                try_no
                >=
                s1.TECHNICAL_MAX_TRIES
            ):
                die(
                    f"{cid}: exhausted "
                    "technical retries after "
                    "transport/provider errors"
                )

        delay = (
            s1.TECHNICAL_BACKOFF_SECONDS[
                min(
                    try_no - 1,
                    len(
                        s1.TECHNICAL_BACKOFF_SECONDS
                    ) - 1,
                )
            ]
        )

        print(
            f"{cid}: technical failure; "
            "retrying identical call in "
            f"{delay}s...",
            flush=True,
        )

        time.sleep(
            delay
        )

    raise AssertionError(
        "unreachable"
    )


# =============================================================================
# COMMANDS
# =============================================================================

def print_state(
    plan_hash: str,
    rows: dict[str, dict[str, Any]],
) -> None:

    print(
        "Parent Stage-A plan SHA256: "
        f"{EXPECTED_STAGE_A_PLAN_SHA256}"
    )

    print(
        "Frozen Stage-B plan SHA256: "
        f"{plan_hash}"
    )

    print(
        "Stage-A audited-prefix "
        "verification: PASS"
    )

    print(
        "Stage-B parser self-tests: PASS"
    )

    print(
        f"Audited prefixes: "
        f"{len(AUDITED_IDS)}/10"
    )

    print(
        "Planned Stage-B calls: 50"
    )

    print(
        "Successful Stage-B generations "
        f"already stored: {len(rows)}/50"
    )

    print(
        "Randomisation seed: "
        f"{s1.STAGE_B_RANDOM_SEED}"
    )

    print(
        "Execution: sequential in "
        "frozen random order"
    )


def run_dry() -> None:

    plan, plan_hash = (
        ensure_plan()
    )

    rows = load_rows(
        plan,
        plan_hash,
    )

    write_status(
        plan,
        plan_hash,
        rows,
    )

    print_state(
        plan_hash,
        rows,
    )

    print()

    print(
        "DRY RUN ONLY: zero "
        "Stage-B API calls were made."
    )

    print(
        f"Plan: {PLAN_PATH}"
    )

    print(
        f"Preregistration: "
        f"{PREREG_PATH}"
    )


def run_execute() -> None:

    plan, plan_hash = (
        ensure_plan()
    )

    rows = load_rows(
        plan,
        plan_hash,
    )

    write_status(
        plan,
        plan_hash,
        rows,
    )

    key = s1.get_api_key()

    print_state(
        plan_hash,
        rows,
    )

    if len(rows) == 50:

        print(
            "Stage B already complete. "
            "No API calls made."
        )

        return

    print()

    print(
        "Beginning Stage B. "
        "No outcome values or choices "
        "will be printed."
    )

    print(
        "Successful model noncompliance "
        "is retained and never regenerated."
    )

    print()

    for call in plan["calls"]:

        cid = call["call_id"]

        if cid in rows:
            continue

        messages = messages_for(
            plan,
            call,
        )

        row = api_call(
            plan_hash,
            call,
            messages,
            key,
        )

        # Successful API generation is written
        # immediately. No parser or outcome
        # analysis is run during execution.
        s1.append_jsonl(
            RAW_PATH,
            row,
        )

        rows[cid] = row

        write_status(
            plan,
            plan_hash,
            rows,
        )

        print(
            f"Completed {len(rows)}/50: "
            "execution slot "
            f"{call['execution_index']:02d}",
            flush=True,
        )

    if len(rows) != 50:
        die(
            f"execution ended at "
            f"{len(rows)}/50 successful "
            "generations"
        )

    print()

    print(
        "STAGE B COMPLETE: "
        "50/50 successful model "
        "generations stored."
    )

    print(
        f"Raw results: {RAW_PATH}"
    )

    print(
        "STOP HERE. Do not rerun or "
        "inspect individual outcomes yet."
    )


def main() -> None:

    parser = argparse.ArgumentParser()

    group = (
        parser
        .add_mutually_exclusive_group(
            required=True
        )
    )

    group.add_argument(
        "--dry-run",
        action="store_true",
    )

    group.add_argument(
        "--execute",
        action="store_true",
    )

    args = parser.parse_args()

    if args.dry_run:
        run_dry()

    else:
        run_execute()


if __name__ == "__main__":
    main()