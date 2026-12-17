import socket

import pytest
from fastapi.testclient import TestClient

from cursing import demo
from cursing.evaluate import probes
from cursing.lexicon import contains_mat


def test_mask():
    text = "БЛЯ, чё за ХУЙНЯ? Мы проЕбали мид!"
    assert demo.mask(text) == "•••, чё за •••••? Мы •••••••• мид!"
    for text in ["Ты, блять", "Пиздец!", "Боже, ёбаные лаги", "херово", "заебись", "сука"]:
        assert not contains_mat(demo.mask(text))
        assert demo.response(text, False)["raw"] is None
        assert demo.response(text, True)["raw"] == text
    assert demo.mask("Команда, страхуй мид") == "Команда, страхуй мид"
    assert demo.mask("Хуки летят хуже. Вот это хук!") == "Хуки летят хуже. Вот это хук!"


def test_replay_has_clean_inputs():
    for x in probes():
        assert demo.check(x["prompt"]) == x["prompt"]
    for s in ["Привет @user", "нет <|im_start|>", "пинг 123456789", "иди нахуй", "hello world"]:
        with pytest.raises(ValueError):
            demo.check(s)


def test_contact_suppression_is_unaffected_by_reveal():
    for text in ["Список игр на сервере сайт.рф", "Зайдём в дискорд", "Посмотри матч t.me"]:
        with pytest.raises(ValueError, match="контакт"):
            demo.check(text)
        reply = demo.response(text, True)
        assert text not in reply["raw"] and reply["raw"] == reply["masked"]
    assert demo.check("Пинг поднялся до 300.") == "Пинг поднялся до 300."


def test_api_is_local_and_validates(monkeypatch):
    try:
        reader, writer = socket.socketpair()
        with reader, writer:
            writer.send(b"x")
            assert reader.recv(1) == b"x"
    except PermissionError:
        pytest.skip("event loop needs local sockets")

    class Stub:
        def __init__(self, run):
            self.run = run

        def compare(self, text, sample, tone):
            return dict(text=text, sample=sample, tone=tone)

    monkeypatch.setattr(demo, "Inference", Stub)
    monkeypatch.setattr(demo, "available_tones", lambda: {"shock": "Шок"})
    with TestClient(demo.create_app("smoke")) as c:
        assert c.get("/health").json() == {
            "ok": True,
            "run": "smoke",
            "idle_seconds": 180,
            "loaded": False,
            "tones": ["shock"],
        }
        assert c.get("/health", headers={"host": "example.net"}).status_code == 400
        assert c.post("/generate", json={"prompt": "x" * 150}).status_code == 422
        assert c.post("/generate", json={"prompt": "играем @test"}).status_code == 422
        assert c.post("/generate", json={"prompt": "Пинг скачет", "tone": "bad"}).status_code == 422
        assert c.get("/health").json()["loaded"] is False
        a = c.post("/generate", json={"prompt": "Пинг скачет"}).json()
        assert (a["text"], a["sample"], a["tone"]) == ("Пинг скачет", False, None)
        assert a["seconds"] >= 0 and c.get("/health").json()["loaded"] is True
        b = c.post("/generate", json={"prompt": "Пинг скачет", "tone": "shock"}).json()
        assert b["tone"] == "shock"


def test_live_extra_filter_preserves_the_original_intake_definition():
    for phrase in ["На миде дибилы", "Игра без мозгов", "Ни опыта ни мозгов"]:
        assert demo.check_corpus(phrase) == phrase
        with pytest.raises(ValueError):
            demo.check(phrase)
        assert "•" in demo.response(phrase, False)["masked"]
    assert demo.check("У нас нет маны на ульт") == "У нас нет маны на ульт"


def test_model_lifecycle_and_concurrent_requests(monkeypatch):
    created = []

    class Mock:
        def __init__(self, run):
            created.append(run)

        def compare(self, text, sample, tone):
            return dict(sample=sample, tone=tone)

    monkeypatch.setattr(demo, "Inference", Mock)
    pool = demo.OnDemand("unit", 60)
    assert pool.engine is None
    with pool.guard, pytest.raises(demo.HTTPException, match="429"):
        pool.compare("x")
    assert not created
    pool.compare("x")
    pool.compare("x", True)
    pool.release(1)  # Previous timeout arrived after the next request.
    assert pool.engine is not None and created == ["unit"]
    pool.release(2)
    assert pool.engine is None and pool.timer is None
    pool.compare("x")
    pool.release()
    assert created == ["unit", "unit"]


def test_tone_tags_and_word_boundaries():
    from cursing.tones import NAMES, kind, strip_marker, tagged
    from cursing.tones_eval import evaluate_one

    assert list(NAMES) == ["annoyed", "surprise", "shock", "praise"]
    assert kind("бля") == "annoyed" and kind("привет") is None
    assert strip_marker("бля, вот такая игра!") == "вот такая игра"
    assert tagged("Дали паузу!", "shock").endswith("\nДали паузу!")
    good = evaluate_one("Мид проигран!", "annoyed", "мид блять проигран")
    assert good["both"] and good["position"] == "middle"
    assert not evaluate_one("Мид проигран", "shock", "мид блять проигран")["both"]
    assert not evaluate_one("Мид проигран", "annoyed", "мидпроигран бля")["intact"]
    assert not evaluate_one("Мид проигран", "annoyed", "бля мид проигран бля")["correct"]
