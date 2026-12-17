import hashlib

import numpy as np
import polars as pl
import pytest

from cursing.curate import fingerprint
from cursing.fetch import CAP, Budget, Item, plan, verify
from cursing.forum import edges
from cursing.lexicon import contains_mat, features, russian_like
from cursing.pairs import compare, pair_candidates


@pytest.mark.parametrize(
    "text,flag",
    [
        ("да бляяять", True),
        ("ПроЕБАЛ линию", True),
        ("поХУЙ", True),
        ("Ну это пиздец...", True),
        ("он разъебал башню", True),
        ("Я в ахуе", True),
        ("Страхуй на миду", False),
        ("Употреблять хлеб", False),
        ("себе и тебя", False),
        ("команда рубля", False),
        ("оскорблять", False),
        ("ебать лаги", True),
        ("ебало1", False),
        ("хулиган", False),
        ("бляха", False),
        ("ребята", False),
        ("блин, сука", False),
        ("Мебель в подъезде", False),
        ("на небе облако", False),
        ("п*здец", False),
        ("х у й", False),
        ("веб-дизайн", False),
        ("небо", False),
    ],
)
def test_lexicon_engines_agree(text, flag):
    assert contains_mat(text) == flag
    assert features(pl.DataFrame({"text": [text]}))["mat"][0] == flag


def test_language_and_contacts():
    messages = ["я", "gg wp", "финал!", "привіт", "йцущabc", "GG, я проиграл!", "я 100% на миде"]
    assert features(pl.DataFrame({"text": messages}))["ru"].to_list() == [
        russian_like(t) for t in messages
    ]
    values = [
        "t.me/xyz",
        "@user",
        "связь +7 (999) 555-23-23",
        "test@example.com",
        "<|im_start|>",
        "норм матч",
    ]
    assert features(pl.DataFrame({"text": values}))["contact"].to_list() == [True] * 5 + [False]
    assert fingerprint("Ёж.  ПОБЕДИЛ!") == fingerprint("еж победил")


def test_no_bridge_or_leak_between_chats():
    q = pl.DataFrame(
        {
            "match": [1] * 9 + [2] * 3,
            "time": [0, 1, 2, 3, 4, 4, 5, 6, 7, 0, 1, 62],
            "slot": [0, 1, 0, 1, 2, 3, 4, 4, 5, 5, 6, 7],
            "text": [
                "один",
                "два",
                "@ник",
                "три",
                "пять",
                "шесть",
                "семь",
                "восемь",
                "девять",
                "десять",
                "новый",
                "поздно",
            ],
        }
    ).with_row_index("row")
    pairs = pair_candidates(features(q))
    assert pairs["row"].to_list() == [1, 8, 10]
    assert pairs["context"].to_list() == ["один", "восемь", "десять"]
    with pytest.raises(ValueError):
        pair_candidates(features(q.reverse()))


def test_forum_parent_in_any_order():
    comments = dict(
        id=[1, 2, 3, 4, 5, 6],
        parent_id=[3, 0, 2, 99, 5, 2],
        text_markdown=["ok"] * 6,
        author_id=[1, 2, 3, 3, 2, 2],
        timestamp=[4, 1, 3, 4, 8, 12],
    )
    assert list(edges(comments)) == [(2, 5), (None, 0), (1, 5), (None, 1), (4, 2), (1, 4)]
    comments["id"][0] = 2
    with pytest.raises(ValueError):
        list(edges(comments))


def test_cluster_contrast():
    obs = compare(np.array([[4, 2, 2, 2], [6, 1, 3, 0]]))
    assert obs["p0"] == 0.3 and obs["p1"] == 0.4
    assert obs["difference"] == pytest.approx(0.1)
    assert obs["within"] == pytest.approx(1 / 6)


def test_fetch_limits_and_corruption(tmp_path):
    items = list(plan())
    assert len({i.dest for i in items}) == len(items)
    assert sum(i.size for i in items) < CAP < 100_000_000_000
    ledger = tmp_path / "used"
    Budget(ledger, 10).reserve(8)
    with pytest.raises(ValueError):
        Budget(ledger, 10).reserve(3)
    part = tmp_path / "test"
    part.write_bytes(b"abc")
    item = Item("test", "", part, 3, hashlib.sha256(b"abc").hexdigest())
    verify(item, part, {})
    part.write_bytes(b"abd")
    with pytest.raises(ValueError):
        verify(item, part, {})
