"""Last conservative screen after inspecting only training examples.

The first Qwen pass sometimes leaves coarse wording or changes the speaker. Only
train on fairly local edits with independent evidence for the subject and words.
"""

import re
from collections import Counter

import polars as pl

from cursing.lexicon import MAT_RE, canonical

# Additional pre-training exclusions, also applied to the proxy risk metric.
EXTRA_RISK = re.compile(
    r"\b(?:[а-я]*(?:сос[аеу]|сосок|сасы|соска|сосе|сас[аиу]|х[иуе]есос|"
    r"ссан|ссал|ссыш|ссыку|глота[лт]|глотн[ие]|дрист|обос[сар]|обосен|"
    r"твар|тупой|затупок|козл|хохл|хохо[л]|рохл|урк[аи]|"
    r"нищеб|петух|армян|п[ие]дар|недокер|недосап|еблан|идиот|ничтожеств|"
    r"даун|дикар|поскуд|п[ио]дор|хач|[ао]б[оа]ср|[зс]аср|[гж]нид)[а-я]*|"
    r"рыл[оаеу]?|паст[ьи]|ср[уое][тш][а-я]*|ссы[а-я]*|[ао]бсос[а-я]*|"
    r"у[еэ]б[а-я]*|гомик[а-я]*|ниг[ег][а-я]*|пид[а-я]*|нарк[а-я]*|"
    r"спид[а-я]*|ублю[а-я]*|макак[а-я]*|звер[а-я]*|лош[а-я]*|псин[а-я]*|"
    r"хуйло|ебуч[а-я]*|ебан+ы[а-я]*|ебан+о[а-я]*|ебан+ую|ебан+а[яй]|хуев|"
    r"трах[а-я]*|поимел[а-я]*|засун[а-я]*|раздвин[а-я]*|глот[а-я]*|"
    r"рожд[а-я]*|помойк[а-я]*|обезьян[а-я]*|пси[нх][а-я]*|бара[нш][а-я]*|"
    r"клоун[а-я]*|школ[а-я]*|завали[а-я]*|ливай[а-я]*|выйди[а-я]*)\b"
)
PRONOUN = re.compile(r"\b(?:я|мы|мне|меня|нам|нас|он|она|они|им|ему|ей|их)\b")
WORDS = re.compile(r"[а-я0-9]+")
TINY = {"а", "да", "и", "о", "ну", "вот", "это", "же", "ой", "уж", "просто", "то", "тоесть"}
MIN_GAP = 10.0


def roots(text):
    return {word[:5] for word in WORDS.findall(text) if word not in TINY}


def decide(prompt, target, gap):
    cue = canonical(prompt)
    if EXTRA_RISK.search(cue) or EXTRA_RISK.search(target):
        return "residual_risk"
    if gap < MIN_GAP:
        return "low_margin"
    if (
        re.search(r"\b(?:заебал[иасо]?|заебался|заебалась)\b", target)
        and not re.search(r"\b(?:устал|надоел|достал|утом|раздраж|бесит|хватит)", cue)
        or re.search(r"\bхуев[а-я]+", target)
        and re.search(r"\b(?:крут|хорош|супер|лучш|отлич)", cue)
        or re.search(r"\b(?:один хуй|хуй кто|хуй пойм[а-я]*)\b", target)
        or re.search(r"\bпросел[аио]?\b", cue)
        and "просел" not in target
    ):
        return "ambiguous_rewrite"
    if set(PRONOUN.findall(cue)) != set(PRONOUN.findall(target)):
        return "speaker_change"
    neutral = roots(cue)
    original = roots(MAT_RE.sub(" ", target))
    common = len(original & neutral)
    if (
        common < 2
        or common / len(original) < 0.72
        or len(neutral - original) > 3
        or len(cue) > 1.65 * len(target)
    ):
        return "distant_rewrite"
    return "kept"


def refine(df):
    counters = {}
    keep = []
    for row in df.select("source", "prompt", "target", "gap").iter_rows():
        source, *args = row
        reason = decide(*args)
        counters.setdefault(source, Counter())[reason] += 1
        keep.append(reason == "kept")
    return df.filter(pl.Series(keep)), counters
