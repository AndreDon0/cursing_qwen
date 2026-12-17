"""Profile a large, threaded comparison corpus without retaining comment text or authors."""

import argparse
import io
import multiprocessing
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import orjson
import polars as pl
import pyarrow.parquet as pq
import zstandard as zstd

from cursing.ingest import OUT, RAW, REPORT, save_json
from cursing.lexicon import features

DEST = OUT / "forum"


def edges(comments):
    """Use actual IDs, not serialization order. Indices are local to a single post."""
    ids = comments["id"]
    parents = comments["parent_id"]
    texts = comments["text_markdown"]
    authors = comments["author_id"]
    times = comments["timestamp"]
    if not len(ids) == len(parents) == len(texts) == len(authors) == len(times):
        raise ValueError("Mismatched comment vectors")
    index = {ident: i for i, ident in enumerate(ids)}
    if len(index) != len(ids) or None in index or 0 in index:
        raise ValueError("Invalid comment primary key within post")
    for pos, parent in enumerate(parents):
        j = index.get(parent)
        if j is None:
            relation = 0 if parent == 0 else 1  # top level, or missing parent
        elif j == pos or times[pos] < times[j]:
            relation = 2
        elif not authors[j] or not authors[pos] or min(authors[j], authors[pos]) < 0:
            relation = 3
        elif authors[pos] == authors[j]:
            relation = 4
        else:
            relation = 5
        yield j, relation


def convert(path):
    path = Path(path)
    name = path.name.split(".")[0]
    dest = DEST / f"{name}.parquet"
    stat = DEST / f"{name}.json"
    temp = dest.with_suffix(".partial")
    count = Counter()
    writer = None
    posts, ids, links, relations, texts = [], [], [], [], []
    post_keys = []

    def flush():
        nonlocal writer
        if not ids:
            return
        df = features(
            pl.DataFrame(
                {"post": posts, "id": ids, "text": texts, "relation": relations},
                schema={"post": pl.Int64, "id": pl.Int64, "text": pl.String, "relation": pl.UInt8},
            ),
            full=False,
        )
        parents = pl.Series("idx", links, dtype=pl.UInt32)
        out = df.select(
            "post",
            "id",
            "chars",
            "relation",
            "ru",
            "mat",
            parent_ru=pl.col("ru").gather(parents),
            parent_mat=pl.col("mat").gather(parents),
        ).to_arrow()
        if writer is None:
            writer = pq.ParquetWriter(temp, out.schema, compression="zstd")
        writer.write_table(out)
        posts.clear()
        ids.clear()
        links.clear()
        texts.clear()
        relations.clear()

    with io.BufferedReader(zstd.open(path, "rb"), buffer_size=2**20) as stream:
        for line in stream:
            post = orjson.loads(line)
            comments = post["comments"]
            n = len(comments["id"])
            count["posts"] += 1
            count["with_comments"] += int(n > 0)
            count["comments"] += n
            post_keys.append(post["id"])
            start = len(ids)
            for idx, rel in edges(comments):
                links.append(None if idx is None else idx + start)
                relations.append(rel)
            posts.extend([post["id"]] * n)
            ids.extend(comments["id"])
            texts.extend(comments["text_markdown"])
            count["null_text"] += comments["text_markdown"].count(None)
            if len(ids) >= 150000:
                flush()
    flush()
    writer.close()
    temp.replace(dest)
    pl.DataFrame({"post": post_keys}).write_parquet(DEST / f"{name}.keys")
    save_json(stat, dict(count))
    print(name, dict(count), flush=True)


def aggregate():
    import duckdb

    counts = Counter()
    for path in sorted(DEST.glob("??.json")):
        counts.update(orjson.loads(path.read_bytes()))
    if len(list(DEST.glob("??.json"))) != 20:
        raise ValueError("Need all 20 shards")
    q = duckdb.connect(config={"threads": 8, "memory_limit": "24GB"})
    q.execute(f"create view messages as select * from read_parquet('{DEST}/??.parquet')")

    def query(sql):
        res = q.execute(sql)
        return [
            dict(zip([c[0] for c in res.description], row, strict=True)) for row in res.fetchall()
        ]

    overall = query("""select count(*) n,count(distinct id) unique_comments,
        sum((chars=0)::int) blank, sum(ru) ru, sum(mat) mat, sum(ru and mat) ru_mat,
        sum(relation>=2) resolved, sum(relation=5) other_authors,
        sum(relation=5 and ru and parent_ru) ru_pairs,
        sum(relation=5 and ru and parent_ru and mat) ru_pairs_mat,
        median(chars) median_chars, quantile_disc(chars,0.9) p90_chars
        from messages""")[0]
    assert overall["n"] == counts["comments"]
    unique = query(f"select count(distinct post) n from read_parquet('{DEST}/??.keys')")[0]["n"]
    profile = dict(
        **counts,
        unique_posts=unique,
        **overall,
        relations=query("select relation,count(*) n from messages group by 1 order by 1"),
        contingency=query("""select parent_mat, mat, count(*) n from messages
        where relation=5 and ru and parent_ru group by 1,2 order by 1,2"""),
    )
    save_json(REPORT / "forum.json", profile)
    print(profile, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--aggregate", action="store_true")
    parser.add_argument(
        "--available", action="store_true", help="Process only sharded files already on disk"
    )
    parser.add_argument(
        "--resume", action="store_true", help="Reuse already completed shards with the same rules"
    )
    args = parser.parse_args()
    DEST.mkdir(exist_ok=True, parents=True)
    if not args.aggregate:
        paths = sorted((RAW / "pikabu").glob("??.jsonl.zst"))
        if not args.available and len(paths) != 20:
            raise ValueError("Missing .zst shards")
        if args.resume:
            paths = [p for p in paths if not (DEST / (p.name[:2] + ".json")).exists()]
        os.environ["POLARS_MAX_THREADS"] = "3"
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as workers:
            list(workers.map(convert, paths))
    if not args.available:
        aggregate()


if __name__ == "__main__":
    main()
