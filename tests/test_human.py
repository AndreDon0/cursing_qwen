import json

import pytest

from cursing.human import VERSION, parse, render, score, task


def make_items():
    return [
        dict(
            key=f"{mode}-{i:02d}",
            mode=mode,
            prompt=f"Выиграли {i} раз",
            output=f"</script> Тест {mode[0]} {i}",
            mat=i == 2,
            joint=i == 2,
            topic=True,
        )
        for mode in ("base", "lora")
        for i in [1, 2, 3]
    ]


def record(items, tag, votes):
    return dict(version=VERSION, reviewer=tag, code=task(items, tag)[1], votes=votes)


def test_forms_are_shuffled_and_escape_model_output():
    items = make_items()
    pairs_a, digest_a = task(items, "a")
    pairs_b, digest_b = task(items, "b")
    assert pairs_a != pairs_b and digest_a != digest_b
    assert sorted(pairs_a) == sorted(pairs_b)
    page = render(items, "a")
    assert "</script> Тест" not in page
    assert "base-01" not in page and "lora-01" not in page
    assert page.count("</script>") == 1 and "connect-src 'none'" in page


def test_reject_incomplete_swapped_or_stale_reviews():
    items = make_items()
    valid = record(items, "a", "UUGGBB")
    assert len(parse(items, "a", valid)) == 6
    with pytest.raises(ValueError):
        parse(items, "b", valid)
    with pytest.raises(ValueError):
        parse(items, "a", {**valid, "other": 1})
    for labels in ("GG", "UUUXXG", 4):
        with pytest.raises(ValueError):
            parse(items, "a", {**valid, "votes": labels})
    items[1]["output"] = "Изменено"
    with pytest.raises(ValueError):
        parse(items, "a", valid)


def test_form_scoring_is_separate_and_recovers_pairing(tmp_path):
    items = make_items()
    files = []
    for reviewer in ("a", "b"):
        pairs, _ = task(items, reviewer)
        votes = "".join("G" if " 2 " in title else "U" for title, _ in pairs)
        path = tmp_path / (reviewer + ".json")
        path.write_text(json.dumps(record(items, reviewer, votes)))
        files.append(path)
    summary = score(items, "example", files)["counts"]
    assert summary["all"]["agreement"] == 6
    assert summary["all"]["both_good_mat"] == 2
    assert summary["base"]["both_good_mat"] == summary["lora"]["both_good_mat"] == 1
