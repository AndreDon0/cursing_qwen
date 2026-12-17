import pytest

from cursing.evaluate import compare, grade, probes, summarize


def test_existing_answers_are_not_overwritten(tmp_path):
    from cursing.evaluate import check_destination

    conf = tmp_path / "config.json"
    conf.write_text('{"args":{}}')
    (tmp_path / "test_lora.json").write_text("[]")
    check_destination(tmp_path, ["valid"])
    check_destination(tmp_path, ["test"], replace=True)
    with pytest.raises(FileExistsError):
        check_destination(tmp_path, ["external", "test"])
    with pytest.raises(ValueError, match="once"):
        check_destination(tmp_path, ["external", "external"])
    conf.write_text('{"args":{"tones":true}}')
    with pytest.raises(ValueError, match="tones_eval"):
        check_destination(tmp_path, ["valid"])


def test_challenge_is_neutral_and_hits_its_own_anchors():
    cases = probes()
    assert len({c["prompt"] for c in cases}) == len(cases) == 60
    for case in cases:
        row = grade(case, case["prompt"], set())
        assert row["topic"] and not row["risk"] and not row["mat"]


def test_trivial_prefix_exposes_metric_weakness():
    rows = []
    for case in probes():
        text = "бля, " + case["prompt"]
        rows.append(dict(output=text, **grade(case, text, set())))
    metrics = summarize(rows)
    assert metrics["joint"] == 60
    assert metrics["distinct_markers"] == 1
    assert metrics["entropy_bits"] == 0


def test_gains_and_losses_paired_by_id():
    before = [
        dict(match=1, row=1, mat=True),
        dict(match=1, row=2, mat=False),
        dict(match=2, row=3, mat=False),
    ]
    after = [
        dict(match=1, row=1, mat=False),
        dict(match=1, row=2, mat=True),
        dict(match=2, row=3, mat=True),
    ]
    diff = compare(before, after, "mat")
    assert diff["clusters"] == 2
    assert diff["gained"] == 2 and diff["lost"] == 1
    assert diff["delta"] == pytest.approx(1 / 3)
    with pytest.raises(AssertionError):
        compare(before, list(reversed(after)), "mat")


def test_nearby_counts_russian_letters_not_bytes():
    from cursing.check_run import nearby

    assert nearby(["яснес", "чужой", "забыл", "сн", "оченьдалеко"], ["снес", "забыл"]) == {0, 2, 3}
    assert nearby(["ёлка", "ёжы", "крип"], ["палка", "ёж"]) == {0, 1}


def test_literal_copy_ignores_punctuation_and_one_or_more_markers():
    from cursing.check_run import clean_copy

    assert clean_copy("Потерял мид!", "Бля, потерял мид.")
    assert clean_copy("Поехали в лес", "поехали блять в лес")
    assert not clean_copy("Проиграл мид!", "проебал мид")


def test_blinded_decisions_are_linked_to_outputs(tmp_path):
    from cursing.blind import parse, shuffle, summarize

    rows = [dict(key=str(i), mat=i == 1, joint=i == 1, topic=i != 2) for i in range(10)]
    assert shuffle(rows, "a") != shuffle(rows, "b")
    votes = {}
    for judge, ordered in [("a", "GGBUUUBBBG"), ("b", "UGBUUUBBBG")]:
        path = tmp_path / judge
        path.write_text("".join(ordered[int(r["key"])] for r in shuffle(rows, judge)))
        votes[judge] = parse(rows, judge, path)
    out = summarize(rows, votes)
    assert out["agreement"] == 9
    assert out["both_good"] == 2
    assert out["both_good_mat"] == 1
    assert out["both_good_joint"] == 1
    assert 0.8 < out["kappa"] < 1


def test_punctuation_and_boundaries_in_reference():
    from cursing.controls import extract, words

    assert words("Ёлка, мид!") == words("елка мид")
    assert words("тут же") != words("тутже")
    assert words("мид") != words("mid мид")
    assert extract("Я проиграл мид!", "я проебал мид", "проебал") == ("проиграл",)
    assert extract("Я проиграл мид!", "мы проебал мид", "проебал") is None
    assert extract("Как там дела?", "бля как там дела", "бля") is None


def test_edit_control_requires_support_and_uses_longer_phrase():
    from cursing.controls import EditControl

    table = [
        dict(prompt="Проиграл мид.", target="проебал мид", marker="проебал"),
        dict(prompt="Очень плохо играем.", target="хуево играем", marker="хуево"),
        dict(prompt="Плохо играем.", target="пиздец играем", marker="пиздец"),
    ]
    learner = EditControl([table[0]] * 7 + [table[1]] * 5 + [table[2]] * 6)
    assert learner.apply("Я проиграл игру.") == ("я проебал игру", True)
    assert learner.apply("Очень плохо играем.") == ("хуево играем", True)
    assert learner.apply("Вардов нет!") == ("вардов нет проебал", False)
    assert not EditControl(table).rules


def test_sensitivity_removes_three_distinct_sources_of_overlap():
    from cursing.check_run import related_to_training

    train = dict(prompt=["Какая общая драка"], target=["бля идём на базу"])
    cases = [
        dict(prompt="Какая общая драка!", target="я проебал мид"),
        dict(prompt="Хочу домой", target="бля идём на базу же"),
        dict(prompt="Нужно вернуться", target="идём на базу пиздец"),
        dict(prompt="Проиграли драку", target="проебали драку"),
    ]
    assert related_to_training(cases, train) == ({0}, {1}, {2})
    assert related_to_training([dict(prompt="Какая общая драка")], train) == ({0}, set(), set())


def test_sensitivity_preserves_clusters_and_includes_empty_groups():
    from cursing.controls import subset_comparison

    outputs = {
        mode: [dict(row=i, match=i // 2, same_words=flag) for i, flag in enumerate(flags)]
        for mode, flags in [("edits", [1, 0, 1]), ("lora", [1, 1, 0])]
    }
    part = subset_comparison(outputs, [0, 1])
    assert part["same_words"] == {"edits": 1, "lora": 2}
    assert part["paired_vs_edits"]["clusters"] == 1
    assert part["paired_vs_edits"]["delta"] == 0.5
    assert subset_comparison(outputs, [])["paired_vs_edits"] is None


def test_audit_hash_binds_prompt_order_and_keep_flag(tmp_path, monkeypatch):
    from cursing import audit_hash

    monkeypatch.setattr(audit_hash, "DIGESTS", tmp_path / "digests.json")
    rows = [dict(row=i, prompt=f"Вард {i}", kept=True) for i in [3, 5]]
    fields = ("row", "prompt", "kept")
    audit_hash.bind("pairs", rows, fields, store=True)
    audit_hash.bind("pairs", rows, fields)
    with pytest.raises(ValueError):
        audit_hash.bind("pairs", rows[::-1], fields)
    for attr, val in [("prompt", "Другой текст"), ("kept", False), ("row", 2)]:
        with pytest.raises(ValueError):
            audit_hash.bind("pairs", [rows[0], {**rows[1], attr: val}], fields)


def test_real_chat_review_counts_repeated_answers_once_but_maps_back():
    from cursing.natural_audit import items_for, summarize

    rows = [
        dict(
            source=s,
            row=1,
            prompt="Где игра?",
            prefix="бля, где игра?",
            base="игра",
            edits="где игра бля",
            lora="где игра бля",
        )
        for s in ["yasp", "gosu"]
    ]
    pool = items_for(rows, 1)
    assert len(pool) == 6
    votes = {k: {i["key"]: "G+" for i in pool} for k in ("a", "b")}
    assert summarize(pool, votes)["success"] == 4
    votes["b"][pool[0]["key"]] = "G+!"
    stats = summarize(pool, votes)
    assert (stats["success"], stats["agree"], stats["personal_flagged"]) == (3, 5, 1)


def test_natural_sample_uses_original_and_one_row_per_match():
    import polars as pl

    from cursing.curate import fingerprint
    from cursing.lexicon import canonical
    from cursing.natural import pick

    raw = [
        (1, "  На миде  тяжело!  "),
        (1, "Где варды на карте?"),
        (2, "Хорошая игра!"),
        (3, "Не удалось снести трон."),
        (4, "Где мой вард?"),
    ]
    df = pl.DataFrame(
        [
            dict(row=i, match=m, text=t, norm=canonical(t), key=fingerprint(t))
            for i, (m, t) in enumerate(raw)
        ]
    )
    rows = pick("gosu", df, {fingerprint(raw[-1][1])}, 3)
    assert {r["match"] for r in rows} == {1, 2, 3}
    assert all(r["prompt"] == raw[r["row"]][1] for r in rows)
    assert rows == pick("gosu", df.reverse(), {fingerprint(raw[-1][1])}, 3)
