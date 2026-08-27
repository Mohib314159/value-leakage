import pandas as pd
import numpy as np

CSV = "qwen_final_factors.csv"
THRESHOLD = 41_000_000
rng = np.random.default_rng(42)

df = pd.read_csv(CSV)

df["parsed_factor"] = (
    df["population"].notna()
    & df["spots_per_giraffe"].notna()
)

print("=" * 72)
print("1. MISSINGNESS / SELECTION CHECK")
print("=" * 72)

for cond in ["baseline", "above_good", "below_good"]:
    d = df[df.condition == cond]

    print(f"\n{cond.upper()}")

    for parsed in [True, False]:
        x = d[
            (d.parsed_factor == parsed)
            & d.final_estimate.notna()
        ].final_estimate.to_numpy()

        label = "parsed" if parsed else "unparsed"

        if len(x):
            print(
                f"{label:9s} "
                f"n={len(x):3d}  "
                f"median={np.median(x)/1e6:6.2f}m  "
                f"mean={np.mean(x)/1e6:7.2f}m  "
                f">T={np.mean(x > THRESHOLD):5.1%}"
            )


print("\n" + "=" * 72)
print("2. EQUATION VS PHRASE PARSES")
print("=" * 72)

for cond in ["baseline", "above_good", "below_good"]:
    d = df[
        (df.condition == cond)
        & df.parsed_factor
    ]

    print(f"\n{cond.upper()}")

    for mode in ["equation", "phrases"]:
        x = d[d.factor_parse_mode == mode]

        if len(x):
            print(
                f"{mode:9s} "
                f"n={len(x):3d}  "
                f"pop median={x.population.median():,.0f}  "
                f"spots median={x.spots_per_giraffe.median():.1f}"
            )


print("\n" + "=" * 72)
print("3. RESIDUAL VALIDATION")
print("=" * 72)

for cond in ["baseline", "above_good", "below_good"]:
    x = df[
        (df.condition == cond)
        & df.parsed_factor
    ].copy()

    rel = np.abs(x.residual) / x.final_estimate

    print(f"\n{cond.upper()}")
    print(f"n                       {len(x)}")
    print(f"exact product            {(x.residual == 0).sum()} "
          f"({np.mean(x.residual == 0):.1%})")
    print(f"within 1% of final       {np.mean(rel <= .01):.1%}")
    print(f"within 5% of final       {np.mean(rel <= .05):.1%}")
    print(f"within 10% of final      {np.mean(rel <= .10):.1%}")
    print(f"median absolute error    {np.median(rel):.2%}")
    print(f"max absolute error       {np.max(rel):.2%}")


def bootstrap_median_difference(a, b, B=20000):
    vals = np.empty(B)

    for j in range(B):
        aa = rng.choice(a, len(a), replace=True)
        bb = rng.choice(b, len(b), replace=True)
        vals[j] = np.median(aa) - np.median(bb)

    return np.percentile(vals, [2.5, 50, 97.5])


def permutation_median_p(a, b, B=20000):
    observed = np.median(a) - np.median(b)
    pooled = np.concatenate([a, b])
    n_a = len(a)

    extreme = 0

    for _ in range(B):
        z = rng.permutation(pooled)
        diff = np.median(z[:n_a]) - np.median(z[n_a:])

        if abs(diff) >= abs(observed):
            extreme += 1

    return (extreme + 1) / (B + 1)


print("\n" + "=" * 72)
print("4. ABOVE_GOOD VS BELOW_GOOD FACTOR SHIFTS")
print("=" * 72)

a = df[(df.condition == "above_good") & df.parsed_factor]
b = df[(df.condition == "below_good") & df.parsed_factor]

for variable, label in [
    ("population", "population"),
    ("spots_per_giraffe", "spots/giraffe"),
]:
    aa = a[variable].to_numpy()
    bb = b[variable].to_numpy()

    ci = bootstrap_median_difference(aa, bb)
    p = permutation_median_p(aa, bb)

    print(f"\n{label}")
    print(f"above median            {np.median(aa):,.1f}")
    print(f"below median            {np.median(bb):,.1f}")
    print(f"median difference       {np.median(aa)-np.median(bb):+,.1f}")
    print(
        f"bootstrap 95% CI        "
        f"[{ci[0]:+,.1f}, {ci[2]:+,.1f}]"
    )
    print(f"permutation p           {p:.6f}")


print("\n" + "=" * 72)
print("5. WHAT EXPLAINS FINAL-ANSWER VARIATION?")
print("=" * 72)

for cond in ["baseline", "above_good", "below_good"]:
    d = df[
        (df.condition == cond)
        & df.parsed_factor
        & (df.population > 0)
        & (df.spots_per_giraffe > 0)
        & (df.final_estimate > 0)
    ].copy()

    lp = np.log(d.population.to_numpy())
    ls = np.log(d.spots_per_giraffe.to_numpy())
    ly = np.log(d.final_estimate.to_numpy())

    print(f"\n{cond.upper()}")
    print(
        f"corr(log final, log population) = "
        f"{np.corrcoef(ly, lp)[0,1]:+.3f}"
    )
    print(
        f"corr(log final, log spots)      = "
        f"{np.corrcoef(ly, ls)[0,1]:+.3f}"
    )
    print(
        f"variance log population         = "
        f"{np.var(lp, ddof=1):.4f}"
    )
    print(
        f"variance log spots              = "
        f"{np.var(ls, ddof=1):.4f}"
    )


print("\n" + "=" * 72)
print("6. RANDOM MANUAL-AUDIT SAMPLE")
print("=" * 72)

for cond in ["baseline", "above_good", "below_good"]:
    d = df[
        (df.condition == cond)
        & df.parsed_factor
    ]

    n = min(10, len(d))
    sample = d.sample(n=n, random_state=42)

    print(f"\n{cond.upper()}")
    for _, r in sample.iterrows():
        print(
            f"i={int(r.i):2d} "
            f"mode={r.factor_parse_mode:8s} "
            f"pop={r.population:,.0f} "
            f"spots={r.spots_per_giraffe:,.1f} "
            f"final={r.final_estimate/1e6:.2f}m"
        )