from types import SimpleNamespace

import polars as pl
import pytest
import torch
import torch.nn.functional as F

from cursing.dataset import assemble, classify
from cursing.train import Example, anneal, collate, nll, validate


class Tiny(torch.nn.Module):
    def forward(self, input_ids, use_cache, logits_to_keep):
        logits = F.one_hot(input_ids + 1, num_classes=24).float() * 3
        return SimpleNamespace(logits=logits[:, -logits_to_keep:])


def test_loss_is_answer_only_and_one_token_shifted():
    batch = [
        Example([1, 2, 3], [4, 5, 6]),
        Example([8, 5], [6, 1]),
        Example([1, 3, 7, 5], [6, 2, 1]),
    ]
    ids, y, actual = collate(batch, 0, "cpu")
    assert actual == 17
    assert y.tolist() == [[-100, 4, 5, 6, -100], [6, 1, -100, -100, -100], [-100, -100, 6, 2, 1]]
    model = Tiny().train()
    total, count, _ = nll(model, batch, 0, "cpu")
    full = 0
    for ex in batch:
        tokens = torch.tensor(ex.context + ex.answer)
        logits = F.one_hot(tokens[:-1] + 1, num_classes=24).float() * 3
        full += F.cross_entropy(
            logits[len(ex.context) - 1 :], torch.tensor(ex.answer), reduction="sum"
        )
    assert total.item() == pytest.approx(full.item())
    assert count == 8
    assert validate(model, batch, 0, 2, "cpu") == pytest.approx(full.item() / 8)
    assert model.training
    assert ids.shape == (3, 6)


def test_schedule():
    assert anneal(1, 100, 1) == pytest.approx(1 / 6)
    assert anneal(6, 100, 1) == pytest.approx(1.0)
    assert anneal(100, 100, 1) == pytest.approx(0.1)


def test_neutral_rejections():
    target = "бля опять просели фпс"
    assert classify("Опять просели фпс.", target) == "ok"
    assert classify("Опять бля просели фпс.", target) == "not_neutral"
    assert classify("0", target) == "teacher_skip"
    assert classify("Опять нет маны", target) == "topic_missing"
    assert classify("Опять просели фпс @abc", target) == "malformed"


def test_external_never_participates():
    df = pl.DataFrame(
        dict(
            row=[1, 2, 3, 4],
            match=[4, 5, 6, 4],
            source=["gosu", "gosu", "gosu", "yasp"],
            norm=["бля где мой фарм", "я проебал фарм", "где блять мой фарм", "я бля фармлю"],
            prompt=["Где мой фарм?", "Я потерял фарм", "где мой фарм!", "Я сейчас фармлю."],
            key=["a", "b", "c", "d"],
            marker=["бля", "проебал", "блять", "бля"],
            split=["train", "test", "valid", "train"],
            topic=["фарм"] * 4,
        )
    )
    z, reasons = assemble(df)
    assert z["split"].to_list() == ["train", "test", "external"]
    assert reasons["gosu"]["duplicate"] == 1


@pytest.mark.parametrize(
    ("cue", "target", "gap", "expected"),
    [
        ("У нас упал трон.", "у нас бля упал трон", 16, "kept"),
        ("Мы проиграли мид.", "я проебал мид", 14, "speaker_change"),
        ("Нам просели паузы.", "нам заебали паузы", 21, "ambiguous_rewrite"),
        ("Он проиграл лайн.", "он проебал лайн", 1, "low_margin"),
        ("Он проиграл лайн.", "он проебал свой длинный мид и лайн", 18, "distant_rewrite"),
        ("Зачем играть так?", "нахуй играть с тупой командой", 22, "residual_risk"),
    ],
)
def test_refinement(cue, target, gap, expected):
    from cursing.refine import decide

    assert decide(cue, target, gap) == expected
