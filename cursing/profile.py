"""Profile each source at its native grain. Preserve repeated messages for EDA."""

import polars as pl

from cursing.ingest import OUT, RAW, REPORT, save_json
from cursing.lexicon import FAMILIES, features


def summary(df):
    return df.select(
        n=pl.len(),
        blank=(pl.col("chars") == 0).sum(),
        ru=pl.col("ru").sum(),
        mat=pl.col("mat").sum(),
        ru_mat=(pl.col("mat") & pl.col("ru")).sum(),
        ru_rough_only=(pl.col("ru") & pl.col("rough") & ~pl.col("mat")).sum(),
        contacts=pl.col("contact").sum(),
        norm_types=pl.col("norm").n_unique(),
        p10=pl.col("chars").quantile(0.10),
        median=pl.col("chars").median(),
        p90=pl.col("chars").quantile(0.90),
        p99=pl.col("chars").quantile(0.99),
        longest=pl.col("chars").max(),
        one_word=(pl.col("words") == 1).sum(),
    ).row(0, named=True)


def chat_profile(key):
    df = pl.read_parquet(OUT / f"{key}_raw.parquet")
    # Keep peak temporary string memory low.
    table = pl.concat([features(batch).drop("text") for batch in df.iter_slices(1000000)])
    del df
    table.write_parquet(OUT / f"{key}.parquet", compression="zstd")
    russian = table.filter(pl.col("ru"))
    swearing = russian.filter(pl.col("mat"))
    result = dict(all=summary(table), ru=summary(russian), ru_mat=summary(swearing))
    result["families"] = swearing.select(
        **{k: pl.col("norm").str.contains(v).sum() for k, v in FAMILIES.items()}
    ).row(0, named=True)
    bymatch = table.group_by("match").agg(
        pl.len().alias("messages"),
        pl.col("ru").sum(),
        (pl.col("ru") & pl.col("mat")).sum().alias("strong"),
        pl.col("slot").n_unique().alias("players"),
    )
    result["match_stats"] = bymatch.select(
        n=pl.len(),
        any_ru=(pl.col("ru") > 0).sum(),
        any_ru_mat=(pl.col("strong") > 0).sum(),
        single_player=(pl.col("players") == 1).sum(),
        single_message=(pl.col("messages") == 1).sum(),
        median=pl.col("messages").median(),
        p95=pl.col("messages").quantile(0.95),
        longest=pl.col("messages").max(),
    ).row(0, named=True)
    result["phase"] = (
        table.with_columns(
            phase=pl.when(pl.col("time") < 0)
            .then(pl.lit("before"))
            .when(pl.col("time") < 600)
            .then(pl.lit("0-10"))
            .when(pl.col("time") < 1200)
            .then(pl.lit("10-20"))
            .when(pl.col("time") < 1800)
            .then(pl.lit("20-30"))
            .when(pl.col("time") < 2400)
            .then(pl.lit("30-40"))
            .otherwise(pl.lit("40+"))
        )
        .group_by("phase")
        .agg(
            pl.len().alias("n"),
            pl.col("ru").sum(),
            (pl.col("mat") & pl.col("ru")).sum().alias("ru_mat"),
        )
        .sort("phase")
        .to_dicts()
    )
    return result


def labels():
    df = pl.concat(
        [
            pl.read_parquet(path).with_columns(split=pl.lit(path.stem.split("-")[0]))
            for path in sorted((RAW / "klamas/data").glob("*.parquet"))
        ]
    )
    df = features(df)
    a = df.filter(pl.col("split") == "train").select("norm").unique()
    b = df.filter(pl.col("split") == "test").select("norm").unique()
    crosstab = df.group_by("label", "mat").len().sort("label", "mat").to_dicts()
    return dict(
        all=summary(df),
        nulls=df.null_count().row(0, named=True),
        crosstab=crosstab,
        crosstab_ru=df.filter(pl.col("ru"))
        .group_by("label", "mat")
        .len()
        .sort("label", "mat")
        .to_dicts(),
        blanks_by_label=df.filter(pl.col("chars") == 0)
        .group_by("label")
        .len()
        .sort("label")
        .to_dicts(),
        norm_overlap=a.join(b, on="norm").height,
        conflicts=df.group_by("norm")
        .agg(pl.col("label").n_unique().alias("k"))
        .filter(pl.col("k") > 1)
        .height,
        by_split=df.group_by("split", "label", "mat")
        .len()
        .sort("split", "label", "mat")
        .to_dicts(),
    )


if __name__ == "__main__":
    results = {"klamas": labels()}
    print("klamas", results["klamas"], flush=True)
    for k in ["yasp", "gosu"]:
        results[k] = chat_profile(k)
        print(k, results[k], flush=True)
    save_json(REPORT / "profile.json", results)
