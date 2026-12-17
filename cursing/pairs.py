"""Adjacency is a proxy. Measure its sensitivity and contrast with parent links."""

import argparse
import math

import polars as pl

from cursing.ingest import OUT, REPORT, save_json


def pair_candidates(messages):
    """Shift in the original order, before removing any noisy rows.

    Only allow both endpoints to have unambiguous timestamps. A deleted ad,
    invalid slot or third-language line must never create an artificial neighbour.
    """
    t = pl.col("time")
    m = pl.col("match")
    if messages.select(
        ((m.cast(pl.Int64).diff() < 0) | ((m == m.shift(1)) & (t < t.shift(1)))).any()
    ).item():
        raise ValueError("Expected chronological, match-contiguous input")
    bad_time = ((m == m.shift(1)) & (t == t.shift(1))) | ((m == m.shift(-1)) & (t == t.shift(-1)))
    ok = (
        pl.col("ru")
        & ~pl.col("contact")
        & pl.col("slot").is_between(0, 9)
        & ~bad_time.fill_null(False)
    )
    both = ok & ok.shift(1) & (m == m.shift(1)) & (pl.col("slot") != pl.col("slot").shift(1))
    return (
        messages.select(
            "match",
            "row",
            gap=t - t.shift(1),
            mat="mat",
            prev=pl.col("mat").shift(1),
            valid=both,
            context=pl.col("norm").shift(1),
            target="norm",
        )
        .filter(
            pl.col("valid")
            & (pl.col("gap") > 0)
            & (pl.col("gap") <= 60)
            & (pl.col("target") != pl.col("context"))
        )
        .drop("valid")
    )


def compare(counts):
    """Difference in proportions. Match/post-clustered sandwich SE, finite cluster correction."""
    import numpy as np

    # n0, hits0, n1, hits1 per independent cluster
    a, x, b, y = counts.astype(np.float64, copy=False).T
    n0, n1 = a.sum(), b.sum()
    p0, p1 = x.sum() / n0, y.sum() / n1
    influence = (y - p1 * b) / n1 - (x - p0 * a) / n0
    k = len(a)
    se = math.sqrt(float(influence @ influence) * k / (k - 1))
    mixed = (a > 0) & (b > 0)
    # Within-cluster contrast: same weight for every chat that has both types of predecessor.
    delta = y[mixed] / b[mixed] - x[mixed] / a[mixed]
    mean = float(delta.mean())
    within_se = float(delta.std(ddof=1) / math.sqrt(len(delta)))
    return dict(
        n=int(n0 + n1),
        clusters=k,
        no_prior=int(n0),
        after_clean=int(x.sum()),
        prior=int(n1),
        after_mat=int(y.sum()),
        p0=p0,
        p1=p1,
        difference=p1 - p0,
        ci95=[p1 - p0 - 1.96 * se, p1 - p0 + 1.96 * se],
        mixed=len(delta),
        within=mean,
        within_ci95=[mean - 1.96 * within_se, mean + 1.96 * within_se],
    )


def stats(q, table, group, prev, where):
    counts = q.sql(f"""select count(*) filter(where not {prev}), count(*) filter(where not {prev} and mat),
                count(*) filter(where {prev}), count(*) filter(where {prev} and mat)
           from {table} where {where} group by {group}""").fetchnumpy()
    import numpy as np

    return compare(np.column_stack(list(counts.values())))


def main():
    import duckdb

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--forum", action="store_true")
    args = parser.parse_args()
    q = duckdb.connect(config={"threads": 8, "memory_limit": "16GB"})
    profiles = {}
    for source in ["gosu", "yasp"]:
        df = pl.read_parquet(OUT / f"{source}.parquet")
        pairs = pair_candidates(df)
        pairs.write_parquet(OUT / f"{source}_pairs.parquet", compression="zstd")
        del df
        q.register("turns", pairs)
        profiles[source] = {
            str(seconds): stats(q, "turns", '"match"', "prev", f"gap<={seconds}")
            for seconds in [5, 10, 20, 30, 60]
        }
        print(source, profiles[source]["20"], flush=True)
        q.unregister("turns")
    save_json(REPORT / "pairs.json", profiles)
    if args.forum:
        if len(list((OUT / "forum").glob("??.parquet"))) != 20:
            raise ValueError("Missing shards")
        forum = stats(
            q,
            f"read_parquet('{OUT}/forum/??.parquet')",
            "post",
            "parent_mat",
            "relation=5 and ru and parent_ru",
        )
        save_json(REPORT / "forum_pairs.json", forum)
        print(forum)


if __name__ == "__main__":
    main()
