"""Check the nine-minute plan, excluding stage directions and the Q&A appendix."""

import re
from pathlib import Path


def check_speech(path=Path("DEFENSE.md"), rate=105):
    speech = path.read_text().split("## Перед защитой", 1)[0]
    assert "{{" not in speech and "}}" not in speech
    assert len(re.findall(r"^## Участник \d", speech, re.M)) == 3
    assert re.findall(r"^### Слайд (\d+)\.", speech, re.M) == [str(i) for i in range(1, 13)]
    previous = total = 0
    for part in speech.split("### ")[1:]:
        title, section = part.split("\n", 1)
        a, b, c, d = map(int, re.findall(r"\d+", title.split("·")[-1]))
        start, end = a * 60 + b, c * 60 + d
        assert start == previous and end > start and b < 60 and d < 60
        previous = end
        body = " ".join(line for line in section.splitlines() if not line.startswith((">", "#")))
        count = len(re.findall(r"[\w]+(?:[.-][\w]+)*", body))
        assert count and count * 60 / (end - start) < 120, title
        print(f"{title} — {count} слов, {count * 60 / (end - start):.0f} слов/мин")
        total += count
    with_breaks = total * 60 / rate + 35
    print(f"{total} слов, при темпе {rate} слов/мин и паузах 35 секунд — {with_breaks:.0f} с")
    assert previous < 540 and with_breaks < 540
    return total, previous


if __name__ == "__main__":
    check_speech()
