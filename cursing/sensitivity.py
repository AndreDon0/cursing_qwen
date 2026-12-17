"""Alternative denominators and robustness checks for the observational analysis."""

import duckdb
import polars as pl

from cursing.ingest import OUT, REPORT, save_json
from cursing.pairs import stats


def main():
    q = duckdb.connect(config={"threads": 8, "memory_limit": "16GB"})
    result = {}
    for source in ["gosu", "yasp"]:
        q.execute(f"""create or replace temp table turns as
               select "match","row",mat,prev from read_parquet('{OUT}/{source}_pairs.parquet')
               where gap<=20""")
        # Odd/even row index yields two disjoint-edge sensitivity samples:
        # each original message can appear at most once in a sample.
        checks = {
            str(parity): stats(q, "turns", '"match"', "prev", f'"row"%2={parity}')
            for parity in [0, 1]
        }
        checks["active"] = stats(
            q,
            """(select * from turns qualify count(*) over (partition by "match") >=20)""",
            '"match"',
            "prev",
            "true",
        )
        d = pl.scan_parquet(OUT / f"{source}.parquet").filter(pl.col("ru"))
        by_length = (
            d.with_columns(
                band=pl.when(pl.col("chars") <= 5)
                .then(pl.lit("3-5"))
                .when(pl.col("chars") <= 10)
                .then(pl.lit("6-10"))
                .when(pl.col("chars") <= 20)
                .then(pl.lit("11-20"))
                .when(pl.col("chars") <= 40)
                .then(pl.lit("21-40"))
                .otherwise(pl.lit("41+"))
            )
            .group_by("band")
            .agg(pl.len().alias("n"), pl.col("mat").sum())
            .sort("band")
            .collect()
        )
        naive = pl.col("norm").str.contains("бля|пизд|ху[йеяюи]|еб")
        compare = (
            d.select(
                naive=naive.sum(),
                naive_only=(naive & ~pl.col("mat")).sum(),
                strict_only=(~naive & pl.col("mat")).sum(),
                likely_collision=(
                    naive
                    & ~pl.col("mat")
                    & pl.col("norm").str.contains(
                        r"\b(?:тебе|тебя|себе|себя|ребят[а-я]*|ребен[а-я]*|хлеб|страхуй)\b"
                    )
                ).sum(),
                share_without_links=pl.col("mat").filter(~pl.col("contact")).mean(),
            )
            .collect()
            .row(0, named=True)
        )
        dd = (
            d.unique(["norm"], keep="first")
            .select(n=pl.len(), mat=pl.col("mat").sum())
            .collect()
            .row(0, named=True)
        )
        result[source] = dict(
            adjacency=checks, by_length=by_length.to_dicts(), naive=compare, unique=dd
        )
    save_json(REPORT / "sensitivity.json", result)


if __name__ == "__main__":
    main()
