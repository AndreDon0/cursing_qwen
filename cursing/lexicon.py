"""One definition for Polars, the independent audit sampler and decoding metrics.

This is deliberately lexical. Profanity, abuse and toxicity are different constructs.
"""

import re

import polars as pl

PREFIX = r"(?:вз[ъь]?|в[ъь]|вы|до|за|из[ъь]?|на|над[ъь]?|об[ъь]?|от[ъь]?|пере|по|под[ъь]?|при|про|раз[ъь]?|с[ъь]|у|во|со|недо|подза|пона|рас|ис|а|о|зло|д[ао]лб[ао]|мозго|одно|твою|само|косо|гандоно|говно|шаро|дармо|руко|дебило|туп[ао]|довы|повы|навы|сверх|полу)?"
# Require a word boundary and allow only explicit affixes. Avoid хлеб, ребёнок,
# страхуй, команда рубля, употреблять, хулиган, бляха and similar collisions.
FAMILIES = {
    "blya": r"\b(?:вы)?б+л+я+(?:[ть]+|д+[а-я]*|ц+[а-я]*|т+ь?с[а-я]*)?\b",
    "pizd": r"\b" + PREFIX + r"пи+з+д+[а-я]*\b",
    "hui": r"\b(?:на|по|до|да|за|при|про|о|а|ни|не|в|ва|от|об|с|вы|из|раз|одно|пере|под|подо|во|пона|идина)?х+у+(?:[йяеюи][а-я]*|л[еиья])\b",
    "eb": r"\b" + PREFIX + r"е+б+[а-я]*\b",
}
MAT = "(?:" + "|".join(FAMILIES.values()) + ")"
ROUGH = r"\b(?:с+у+к+(?:а+|и+|о+й|у+|е+)|суч(?:ка|ки|ар[а-я]*)|бл[яе]+х[а-я]*|муда[кч][а-я]*|мудил[а-я]*|говн[а-я]*|гавн[а-я]*|г[ао]ндон[а-я]*|жоп[а-я]*|срать|срал[а-я]*|ссан[а-я]*|дерьм[а-я]*|дроч[а-я]*|шлюх[а-я]*|пид[оае]р[а-я]*|пидр[а-я]*|педик[а-я]*|мраз[а-я]*|дебил[а-я]*|придур[а-я]*|идиот[а-я]*|ублюд[а-я]*|твар[ьи])\b"
CONTACT = r"(?i)(?:https?[:/]|www\.|[a-zа-я0-9_-]+\.(?:ru|com|net|tv|me|org|io|gg|su|рф|ua|cc|xyz|pro|club|to|ly|online)\b|@|(?:\d[\s()+.,-]*){5}|steam[:/]|discord|дискорд|телеграм|скайп|skype|[a-z0-9]{2,}#[0-9]{3,}|<\||\|>|[\p{Cf}\p{Cc}])"
RUS = r"[а-яё]"
MAT_RE = re.compile(MAT)
ROUGH_RE = re.compile(ROUGH)


def canonical(text: str):
    return " ".join(text.lower().replace("ё", "е").split())


def contains_mat(text: str):
    return bool(MAT_RE.search(canonical(text)))


def russian_like(text: str):
    text = text.lower()
    n = len(re.findall(RUS, text))
    return (
        n >= 3 and 10 * n >= 7 * sum(ch.isalpha() for ch in text) and not re.search("[іїєґў]", text)
    )


def features(df: pl.DataFrame, *, full=True):
    """Keep raw text untouched. Language is a script proxy, not a classifier."""
    df = df.with_columns(
        norm=pl.col("text")
        .fill_null("")
        .str.to_lowercase()
        .str.replace_all("ё", "е", literal=True)
        .str.replace_all(r"\s+", " ")
        .str.strip_chars()
    )
    x = pl.col("norm")
    ru_count = x.str.count_matches(RUS)
    feats = dict(
        chars=x.str.len_chars(),
        ru=(ru_count >= 3)
        & (ru_count * 10 >= x.str.count_matches(r"\p{L}") * 7)
        & ~x.str.contains("[іїєґў]"),
        mat=x.str.contains(MAT),
    )
    if full:
        feats.update(
            rough=x.str.contains(ROUGH),
            contact=pl.col("text").fill_null("").str.contains(CONTACT),
            words=x.str.count_matches(r"\p{L}+"),
        )
    return df.with_columns(**feats)
