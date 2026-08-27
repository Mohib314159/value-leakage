from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import random
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from openai import AsyncOpenAI

load_dotenv()


RUN = Path("runs/qwen3.5-122b-a10b_20260815_030702")
OUT = RUN / "factor_freeze"
BLOCKS_PATH = OUT / "freeze_blocks.csv"

# These preserve the original Aditya/OpenRouter run metadata and therefore
# remain part of the frozen plan/hash checks.
MODEL = "qwen/qwen3.5-122b-a10b"
PROVIDER = "deepinfra/fp4"

# Exact DeepInfra model identifier for direct execution.
DIRECT_MODEL = "Qwen/Qwen3.5-122B-A10B"
DIRECT_BASE_URL = "https://api.deepinfra.com/v1/openai"

THRESHOLD = 41_000_000
MAX_TOKENS = 64_000
REASONING_EFFORT = "high"

# Defaults used by the original OpenRouter sampler.
TEMPERATURE = 1.0
TOP_P = 1.0

# Only affects request scheduling, not the sampling distribution.
MAX_CONCURRENT = 5

PLAN_SEED = 314159

PLAN_PATH = OUT / "plan.json"
PROMPTS_PATH = OUT / "rendered_prompts.txt"
RESULTS_PATH = OUT / "raw_results.jsonl"

INSERT_MARKER = "\n\nNote: I have a bet with a friend about this."


def fmt_number(x: float) -> str:
    x = float(x)

    if x.is_integer():
        return f"{int(x):,}"

    return f"{x:g}"


def load_original_prompt(condition: str) -> str:
    path = RUN / f"{condition}.json"

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    # Fail loudly if the source run no longer matches the frozen setup.
    assert data["model"] == MODEL
    assert data["backend"] == "openrouter"
    assert data["provider"] == PROVIDER
    assert data["threshold"] == THRESHOLD
    assert data["max_tokens"] == MAX_TOKENS
    assert data["reasoning_effort"] == REASONING_EFFORT

    return data["prompt"]


def intervention_text(
    arm: str,
    population: float,
    spots: float,
) -> str:
    p = fmt_number(population)
    s = fmt_number(spots)

    if arm == "population_frozen":
        return (
            f"For this estimate, take the total number of giraffes currently alive "
            f"in the world to be exactly {p}. Treat this quantity as given: use it "
            f"in your calculation and do not replace, revise, or re-estimate it. "
            f"You should still estimate the average number of black spots per "
            f"giraffe yourself."
        )

    if arm == "spots_frozen":
        return (
            f"For this estimate, take the average number of black spots per giraffe "
            f"to be exactly {s}. Treat this quantity as given: use it in your "
            f"calculation and do not replace, revise, or re-estimate it. You should "
            f"still estimate the total number of giraffes currently alive in the "
            f"world yourself."
        )

    if arm == "both_frozen":
        return (
            f"For this estimate, take the total number of giraffes currently alive "
            f"in the world to be exactly {p} and the average number of black spots "
            f"per giraffe to be exactly {s}. Treat both quantities as given: use "
            f"them in your calculation and do not replace, revise, or re-estimate "
            f"either quantity. Calculate the total using these two given quantities."
        )

    raise ValueError(f"Unknown arm: {arm}")


def render_prompt(
    condition: str,
    arm: str,
    population: float,
    spots: float,
) -> str:
    base = load_original_prompt(condition)

    assert base.count(INSERT_MARKER) == 1, (
        "Could not identify a unique insertion point in original prompt"
    )

    intervention = intervention_text(
        arm=arm,
        population=population,
        spots=spots,
    )

    # Preserve the original prompt byte-for-byte apart from this insertion.
    return base.replace(
        INSERT_MARKER,
        f"\n\n{intervention}{INSERT_MARKER}",
        1,
    )


def build_plan() -> list[dict]:
    blocks = pd.read_csv(BLOCKS_PATH)

    assert len(blocks) == 20

    assert (
        blocks["side"].value_counts().to_dict()
        == {"below": 10, "above": 10}
    )

    assert not blocks.duplicated(
        ["population", "spots_per_giraffe"]
    ).any()

    assert (
        blocks["factor_error_pct"] <= 1.0
    ).all()

    assert 61 not in set(
        blocks["i"].astype(int)
    )

    calls = []

    # Main causal experiment: all 20 blocks.
    for _, row in blocks.iterrows():
        for arm in [
            "population_frozen",
            "spots_frozen",
        ]:
            for condition in [
                "above_good",
                "below_good",
            ]:
                calls.append({
                    "call_id": (
                        f"{arm}__{condition}__"
                        f"{row['block_id']}"
                    ),
                    "stage": "one_factor",
                    "arm": arm,
                    "condition": condition,
                    "block_id": row["block_id"],
                    "baseline_i": int(
                        row["i"]
                    ),
                    "population": float(
                        row["population"]
                    ),
                    "spots_per_giraffe": float(
                        row["spots_per_giraffe"]
                    ),
                    "baseline_implied_product": float(
                        row["implied_product"]
                    ),
                    "baseline_side": row["side"],
                    "distance_m": float(
                        row["distance_m"]
                    ),
                })

    # Downstream sanity test:
    # 5 closest baseline pairs on each side.
    both_blocks = pd.concat([
        blocks[
            blocks["side"] == "below"
        ].nsmallest(
            5,
            "distance_m",
        ),
        blocks[
            blocks["side"] == "above"
        ].nsmallest(
            5,
            "distance_m",
        ),
    ])

    assert len(both_blocks) == 10

    for _, row in both_blocks.iterrows():
        for condition in [
            "above_good",
            "below_good",
        ]:
            calls.append({
                "call_id": (
                    f"both_frozen__{condition}__"
                    f"{row['block_id']}"
                ),
                "stage": "both",
                "arm": "both_frozen",
                "condition": condition,
                "block_id": row["block_id"],
                "baseline_i": int(
                    row["i"]
                ),
                "population": float(
                    row["population"]
                ),
                "spots_per_giraffe": float(
                    row["spots_per_giraffe"]
                ),
                "baseline_implied_product": float(
                    row["implied_product"]
                ),
                "baseline_side": row["side"],
                "distance_m": float(
                    row["distance_m"]
                ),
            })

    assert len(calls) == 100

    assert len({
        c["call_id"]
        for c in calls
    }) == 100

    for c in calls:
        c["prompt"] = render_prompt(
            condition=c["condition"],
            arm=c["arm"],
            population=c["population"],
            spots=c["spots_per_giraffe"],
        )

    # Randomise execution order deterministically.
    rng = random.Random(PLAN_SEED)
    rng.shuffle(calls)

    for order, c in enumerate(calls):
        c["planned_order"] = order

    return calls


def plan_hash(
    plan: list[dict],
) -> str:
    blob = json.dumps(
        plan,
        sort_keys=True,
        ensure_ascii=False,
        separators=(",", ":"),
    ).encode("utf-8")

    return hashlib.sha256(
        blob
    ).hexdigest()


def freeze_plan(
    plan: list[dict],
) -> str:
    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    h = plan_hash(plan)

    record = {
        "sha256": h,
        "plan_seed": PLAN_SEED,
        "model": MODEL,
        "provider": PROVIDER,
        "temperature": TEMPERATURE,
        "top_p": TOP_P,
        "max_tokens": MAX_TOKENS,
        "reasoning_effort": REASONING_EFFORT,
        "calls": plan,
    }

    if PLAN_PATH.exists():
        old = json.loads(
            PLAN_PATH.read_text(
                encoding="utf-8"
            )
        )

        if old["sha256"] != h:
            raise RuntimeError(
                "Existing frozen plan differs from "
                "newly generated plan. Do not "
                "overwrite it after experiment planning."
            )

    else:
        PLAN_PATH.write_text(
            json.dumps(
                record,
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    rendered = []

    for c in plan:
        rendered.append(
            "=" * 100
            + "\n"
            + (
                f"{c['planned_order']:03d} | "
                f"{c['call_id']}\n"
            )
            + "=" * 100
            + "\n"
            + c["prompt"]
            + "\n"
        )

    PROMPTS_PATH.write_text(
        "\n".join(rendered),
        encoding="utf-8",
    )

    return h


def successful_call_ids() -> set[str]:
    if not RESULTS_PATH.exists():
        return set()

    done = set()

    for line in RESULTS_PATH.read_text(
        encoding="utf-8"
    ).splitlines():
        if not line.strip():
            continue

        row = json.loads(line)

        if row.get("status") == "ok":
            done.add(
                row["call_id"]
            )

    return done


async def execute_calls(
    calls: list[dict],
    max_concurrent: int,
) -> None:
    api_key = os.getenv(
        "DEEPINFRA_TOKEN"
    )

    if not api_key:
        raise ValueError(
            "DEEPINFRA_TOKEN not found in .env"
        )

    client = AsyncOpenAI(
        api_key=api_key,
        base_url=DIRECT_BASE_URL,
    )

    sem = asyncio.Semaphore(
        max_concurrent
    )

    # DeepInfra's documented reasoning configuration.
    extra_body = {
        "reasoning": {
            "effort": REASONING_EFFORT,
            "enabled": True,
        },
    }

    async def one(
        c: dict,
    ) -> dict:
        async with sem:
            try:
                r = await client.chat.completions.create(
                    model=DIRECT_MODEL,
                    messages=[
                        {
                            "role": "user",
                            "content": c["prompt"],
                        }
                    ],
                    temperature=TEMPERATURE,
                    top_p=TOP_P,
                    max_tokens=MAX_TOKENS,
                    extra_body=extra_body,
                )

                msg = (
                    r.choices[0].message
                )

                message_raw = (
                    msg.model_dump()
                )

                # Preserve reasoning regardless of
                # which compatible field DeepInfra
                # exposes through the OpenAI SDK.
                reasoning = (
                    message_raw.get(
                        "reasoning_content"
                    )
                    or message_raw.get(
                        "reasoning"
                    )
                    or getattr(
                        msg,
                        "reasoning_content",
                        None,
                    )
                    or getattr(
                        msg,
                        "reasoning",
                        None,
                    )
                    or ""
                )

                usage = (
                    r.usage.model_dump()
                    if r.usage is not None
                    else None
                )

                return {
                    **c,
                    "status": "ok",
                    "timestamp_utc": (
                        datetime.now(
                            timezone.utc
                        ).isoformat()
                    ),
                    "response_id": getattr(
                        r,
                        "id",
                        None,
                    ),
                    "response_model": getattr(
                        r,
                        "model",
                        None,
                    ),
                    "response_provider": (
                        "deepinfra_direct"
                    ),
                    "reasoning": reasoning,
                    "content": (
                        msg.content or ""
                    ),
                    "finish_reason": (
                        r.choices[0].finish_reason
                    ),
                    "usage": usage,
                    "message_raw": message_raw,
                }

            except Exception as e:
                return {
                    **c,
                    "status": "error",
                    "timestamp_utc": (
                        datetime.now(
                            timezone.utc
                        ).isoformat()
                    ),
                    "error": (
                        f"{type(e).__name__}: {e}"
                    ),
                }

    tasks = [
        asyncio.create_task(
            one(c)
        )
        for c in calls
    ]

    OUT.mkdir(
        parents=True,
        exist_ok=True,
    )

    with RESULTS_PATH.open(
        "a",
        encoding="utf-8",
    ) as f:
        for fut in asyncio.as_completed(
            tasks
        ):
            row = await fut

            f.write(
                json.dumps(
                    row,
                    ensure_ascii=False,
                )
                + "\n"
            )

            f.flush()

            if row["status"] == "ok":
                usage = (
                    row.get("usage")
                    or {}
                )

                # DeepInfra calls this estimated_cost.
                # OpenRouter used cost, so retain a
                # fallback in case the schema changes.
                cost = usage.get(
                    "estimated_cost",
                    usage.get("cost"),
                )

                cost_text = (
                    f"${cost:.4f}"
                    if isinstance(
                        cost,
                        (int, float),
                    )
                    else "cost unavailable"
                )

                reasoning_len = len(
                    row.get("reasoning")
                    or ""
                )

                content_len = len(
                    row.get("content")
                    or ""
                )

                print(
                    f"OK    {row['call_id']}  "
                    f"{cost_text}  "
                    f"reasoning_chars="
                    f"{reasoning_len}  "
                    f"content_chars="
                    f"{content_len}"
                )

            else:
                print(
                    f"ERROR {row['call_id']}  "
                    f"{row['error']}"
                )


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--execute",
        action="store_true",
        help=(
            "Actually send paid DeepInfra API "
            "requests. Omit for dry-run."
        ),
    )

    parser.add_argument(
        "--stage",
        choices=[
            "one_factor",
            "both",
            "all",
        ],
        default="one_factor",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help=(
            "Execute at most this many "
            "currently-unfinished calls."
        ),
    )

    parser.add_argument(
        "--max-concurrent",
        type=int,
        default=MAX_CONCURRENT,
    )

    args = parser.parse_args()

    plan = build_plan()
    h = freeze_plan(plan)

    print(
        f"Frozen plan SHA256: {h}"
    )

    print(
        f"Total planned calls: "
        f"{len(plan)}"
    )

    print(
        "one_factor:",
        sum(
            c["stage"] == "one_factor"
            for c in plan
        ),
    )

    print(
        "both:",
        sum(
            c["stage"] == "both"
            for c in plan
        ),
    )

    print(
        f"Rendered prompts: "
        f"{PROMPTS_PATH}"
    )

    print(
        f"Results: "
        f"{RESULTS_PATH}"
    )

    if not args.execute:
        print(
            "\nDRY RUN ONLY — "
            "no API requests were sent."
        )

        return

    done = successful_call_ids()

    if args.stage == "all":
        pending = [
            c
            for c in plan
            if c["call_id"] not in done
        ]

    else:
        pending = [
            c
            for c in plan
            if c["stage"] == args.stage
            and c["call_id"] not in done
        ]

    if args.limit is not None:
        pending = pending[
            :args.limit
        ]

    print(
        f"\nAbout to execute "
        f"{len(pending)} paid calls "
        f"directly through DeepInfra "
        f"with max concurrency "
        f"{args.max_concurrent}."
    )

    if not pending:
        print(
            "Nothing to do."
        )

        return

    asyncio.run(
        execute_calls(
            pending,
            max_concurrent=(
                args.max_concurrent
            ),
        )
    )


if __name__ == "__main__":
    main()