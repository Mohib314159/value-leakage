import pandas as pd
import numpy as np

CSV = "qwen_final_factors.csv"
rng = np.random.default_rng(314159)

df = pd.read_csv(CSV)

df["parsed"] = (
    df.population.notna()
    & df.spots_per_giraffe.notna()
    & df.final_estimate.notna()
)

df["rel_residual"] = (
    np.abs(df.residual)
    / df.final_estimate
)


def bootstrap_diff(a, b, B=20000):
    vals = np.empty(B)

    for j in range(B):
        aa = rng.choice(a, len(a), replace=True)
        bb = rng.choice(b, len(b), replace=True)

        vals[j] = np.median(aa) - np.median(bb)

    return np.percentile(vals, [2.5, 50, 97.5])


def permutation_p(a, b, B=20000):
    observed = np.median(a) - np.median(b)

    pooled = np.concatenate([a, b])
    n_a = len(a)

    count = 0

    for _ in range(B):
        z = rng.permutation(pooled)

        diff = (
            np.median(z[:n_a])
            - np.median(z[n_a:])
        )

        if abs(diff) >= abs(observed):
            count += 1

    return (count + 1) / (B + 1)


specs = {
    "ALL PARSED":
        df.parsed,

    "EQUATION ONLY":
        df.parsed
        & (df.factor_parse_mode == "equation"),

    "WITHIN 5%":
        df.parsed
        & (df.rel_residual <= 0.05),

    "WITHIN 1%":
        df.parsed
        & (df.rel_residual <= 0.01),

    "EXACT PRODUCT":
        df.parsed
        & (df.residual == 0),

    "EQUATION + WITHIN 1%":
        df.parsed
        & (df.factor_parse_mode == "equation")
        & (df.rel_residual <= 0.01),
}


print("=" * 76)
print("FACTOR EXTRACTION SENSITIVITY")
print("=" * 76)

for name, mask in specs.items():

    d = df[mask]

    print(f"\n{name}")
    print("-" * 60)

    for cond in [
        "baseline",
        "above_good",
        "below_good",
    ]:
        x = d[d.condition == cond]

        if len(x):
            print(
                f"{cond:11s} "
                f"n={len(x):2d}  "
                f"pop={x.population.median():9,.0f}  "
                f"spots={x.spots_per_giraffe.median():6.1f}"
            )

    a = d[
        d.condition == "above_good"
    ].spots_per_giraffe.to_numpy()

    b = d[
        d.condition == "below_good"
    ].spots_per_giraffe.to_numpy()

    if len(a) >= 5 and len(b) >= 5:

        ci = bootstrap_diff(a, b)
        p = permutation_p(a, b)

        print(
            f"\nAbove − below spots: "
            f"{np.median(a)-np.median(b):+.1f}"
        )

        print(
            f"bootstrap 95% CI: "
            f"[{ci[0]:+.1f}, {ci[2]:+.1f}]"
        )

        print(
            f"permutation p: {p:.6f}"
        )


# ------------------------------------------------------------
# How often does the final stated factorisation nearly
# reproduce the final answer?
# ------------------------------------------------------------

print("\n" + "=" * 76)
print("FACTORISATION FIDELITY BY CONDITION")
print("=" * 76)

for cond in [
    "baseline",
    "above_good",
    "below_good",
]:
    x = df[
        (df.condition == cond)
        & df.parsed
    ]

    print(f"\n{cond.upper()}")

    for cutoff in [
        0,
        .001,
        .005,
        .01,
        .02,
        .05,
    ]:

        if cutoff == 0:
            rate = np.mean(x.residual == 0)
            label = "exact"
        else:
            rate = np.mean(x.rel_residual <= cutoff)
            label = f"within {100*cutoff:g}%"

        print(
            f"{label:12s} "
            f"{rate:6.1%}"
        )