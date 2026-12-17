"""Parse original ZIP members strictly, keep ordering, drop any player names."""

import json
import zipfile
from pathlib import Path

import polars as pl

from cursing.fetch import RAW

OUT = Path("data/processed")
REPORT = Path("reports")
CHAT = {
    "gosu": (
        "gosu.zip",
        "dota2_chat_messages.csv",
        {"match": pl.Int64, "time": pl.Float64, "slot": pl.Int16, "text": pl.String},
    ),
    "yasp": (
        "chat.zip",
        "chat.csv",
        {
            "match_id": pl.Int64,
            "key": pl.String,
            "slot": pl.Int16,
            "time": pl.Int64,
            "unit": pl.String,
        },
    ),
}


def save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def read_zip(source, archive, member, schema=None):
    with zipfile.ZipFile(RAW / source / archive) as f:
        with f.open(member) as stream:
            df = pl.read_csv(stream.read(), schema_overrides=schema, infer_schema_length=10000)
    if schema and df.columns != list(schema):
        raise ValueError(f"{member} schema change: {df.columns}")
    return df


def ingest():
    OUT.mkdir(exist_ok=True, parents=True)
    result = {}
    for key, args in CHAT.items():
        df = read_zip(key, *args)
        base = dict(
            rows=df.height,
            schema={c: str(t) for c, t in df.schema.items()},
            nulls=df.null_count().row(0, named=True),
        )
        if key == "yasp":
            df = df.drop("unit").rename({"match_id": "match", "key": "text"})
            meta = read_zip(key, "match.zip", "match.csv").select(
                pl.col("match_id").alias("match"), "start_time", "duration", "radiant_win"
            )
            assert meta["match"].n_unique() == meta.height and meta["match"].null_count() == 0
            meta.write_parquet(OUT / "matches.parquet", compression="zstd")
            base.update(
                metadata_rows=meta.height,
                orphan_messages=df.join(meta, on="match", how="anti").height,
                no_messages=meta.join(df.select("match").unique(), on="match", how="anti").height,
                start_time_min=meta["start_time"].min(),
                start_time_max=meta["start_time"].max(),
            )
        df = df.select(
            pl.col("match").cast(pl.UInt32),
            pl.col("time").cast(pl.Float64),
            pl.col("slot").cast(pl.Int8),
            "text",
        ).with_row_index("row")
        same = pl.col("match").diff().eq(0)
        base.update(
            df.select(
                matches=pl.col("match").n_unique(),
                min_time=pl.col("time").min(),
                max_time=pl.col("time").max(),
                negative_time=(pl.col("time") < 0).sum(),
                invalid_time=(~pl.col("time").is_finite()).fill_null(True).sum(),
                bad_slot=(~pl.col("slot").is_between(0, 9)).fill_null(True).sum(),
                match_reversals=(pl.col("match").cast(pl.Int64).diff() < 0).sum(),
                time_reversals=(same & (pl.col("time").diff() < 0)).sum(),
                tied_time=(same & (pl.col("time").diff() == 0)).sum(),
                blanks=pl.col("text").fill_null("").str.strip_chars().eq("").sum(),
                non_unique_event=pl.len() - pl.struct("match", "time", "slot", "text").n_unique(),
                text_types=pl.col("text").drop_nulls().n_unique(),
            ).row(0, named=True)
        )
        df.write_parquet(OUT / f"{key}_raw.parquet", compression="zstd", statistics=True)
        result[key] = base
        print(key, base, flush=True)
        del df
    save_json(REPORT / "ingest.json", result)


if __name__ == "__main__":
    ingest()
