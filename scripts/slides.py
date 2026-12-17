"""Rebuild the offline 16:9 PDF from the experiment and the corresponding data artifacts."""

import json
import subprocess
from itertools import pairwise
from pathlib import Path

import polars as pl
from reportlab.lib.colors import HexColor
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas

from cursing.demo import mask
from cursing.ingest import OUT, REPORT

W, H = 960, 540
LEFT, RIGHT = 50, 910
BG = "#F5F5EF"
DARK = "#101516"
WHITE = "#F8F9F2"
GREEN = "#336415"
LIME = "#D4FC66"
GRAY = "#4B5956"
GRAY2 = "#BAC5BF"
LINE = "#CFD6D1"
ONYX = "#090C0E"
ACCENT = "#FFAD61"
INK = "#162021"
CLOUD = "#718281"

for name, style in [("Body", "Regular"), ("Bold", "Bold"), ("Italic", "Italic")]:
    path = subprocess.check_output(
        ["fc-match", "-f", "%{file}", f"Carlito:style={style}"], text=True
    ).strip()
    if "Carlito" not in path:
        raise RuntimeError("Install the Carlito family (Regular, Bold and Italic)")
    pdfmetrics.registerFont(TTFont(name, path))


def read(path):
    return json.loads(Path(path).read_text())


def data(name):
    return read(REPORT / f"{name}.json")


def fmt(n, decimals=0):
    return f"{n:,.{decimals}f}".replace(",", " ").replace(".", ",")


def pct(n, total, dp=1):
    return fmt(100 * n / total, dp) + "%"


def width(string, size, face="Body"):
    return pdfmetrics.stringWidth(string, face, size)


class Deck:
    def __init__(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.c = Canvas(str(path), (W, H), pageCompression=1, lang="ru")
        self.c.setTitle("Чат горит. Как научить Qwen ругаться по-русски в Dota 2")
        self.c.setAuthor("Учебный проект «Чат горит»")
        self.c.setCreator("Чат горит")
        self.c.setSubject("Данные игрового чата, проверка лексики и дообучение Qwen3-4B")
        self.boxes = []
        self.issues = []
        self.num = 0

    def text(self, x, y, string, size=20, face="Body", color=None, anchor="left", limit=None):
        """x is left/right/center as requested, y is the baseline from the top."""
        string = str(string)
        dx = width(string, size, face)
        start = x - {"left": 0, "center": dx / 2, "right": dx}[anchor]
        flags = f"slide {self.num} {string!r}"
        if limit is not None and dx > limit + 0.1:
            self.issues.append(f"{flags} width {dx:.1f} > {limit}")
        face_table = pdfmetrics.getFont(face).face.charToGlyph
        if any(ord(c) not in face_table for c in string):
            self.issues.append(f"{flags} missing glyph")
        box = (start, y - size * 0.74, start + dx, y + size * 0.20)
        if box[0] < -1 or box[2] > W + 1 or box[1] < -1 or box[3] > H + 1:
            self.issues.append(f"{flags} out of bounds")
        for prior, label in self.boxes:
            a = min(box[2], prior[2]) - max(box[0], prior[0])
            b = min(box[3], prior[3]) - max(box[1], prior[1])
            if a > 1 and b > 1:
                self.issues.append(f"{flags} overlaps {label!r} ({a:.1f} x {b:.1f})")
        self.boxes.append((box, string))
        self.c.setFont(face, size)
        self.c.setFillColor(HexColor(color or self.ink))
        self.c.drawString(start, H - y, string)
        return start + dx

    def lines(self, x, y, strings, size=20, leading=25, color=None, face="Body", limit=None):
        for i, line in enumerate(strings):
            self.text(x, y + i * leading, line, size, face, color, limit=limit)

    def wrap(self, x, y, s, w, size, leading, max_lines, face="Body", color=None):
        lines = []
        line = ""
        for word in s.split():
            test = (line + " " + word).strip()
            if line and width(test, size, face) > w:
                lines.append(line)
                line = word
            else:
                line = test
        lines.append(line)
        if len(lines) > max_lines:
            self.issues.append(f"slide {self.num} {s} needs {len(lines)} lines")
        self.lines(x, y, lines, size, leading, color, face, limit=w)

    def segment(self, x1, y1, x2, y2, color, weight=1):
        self.c.setStrokeColor(HexColor(color))
        self.c.setLineWidth(weight)
        self.c.line(x1, H - y1, x2, H - y2)

    def bar(self, x, top, w, h, color):
        self.c.setFillColor(HexColor(color))
        self.c.rect(x, H - top - h, w, h, stroke=0, fill=1)

    def point(self, x, y, r, color):
        self.c.setFillColor(HexColor(color))
        self.c.circle(x, H - y, r, stroke=0, fill=1)

    def begin(self, n, section, title, source, dark=False):
        self.num = n
        self.boxes = []
        self.ink, self.mute = (WHITE, GRAY2) if dark else (INK, GRAY)
        self.accent = LIME if dark else GREEN
        self.bar(0, 0, W, H, (DARK if n != 1 else ONYX) if dark else BG)
        self.c.bookmarkPage(f"s{n}")
        self.c.addOutlineEntry(title, f"s{n}")
        if n == 1:
            return
        self.text(LEFT, 44, section.upper(), 14, "Bold", self.accent)
        self.text(LEFT, 92, title, 37, "Bold", limit=860)
        self.text(LEFT, 511, source, 13.5, color=self.mute, limit=811)
        self.text(RIGHT, 511, f"{n:02d}", 14, "Bold", self.mute, "right")

    def end(self):
        self.c.showPage()

    def save(self):
        self.c.save()
        if self.issues:
            raise ValueError("\n".join(self.issues))

    def cover(self):
        self.begin(1, "", "Чат горит", "", True)
        # Original, square image. It occupies the entire right half with its own dark margin.
        self.c.drawImage("assets/cover.png", 455, 17.5, width=505, height=505, mask="auto")
        self.text(LEFT, 66, "ИГРОВОЙ ЧАТ DOTA 2", 16, "Bold", LIME)
        self.text(LEFT, 238, "Чат горит", 88, "Bold", WHITE, limit=410)
        self.lines(
            LEFT, 303, ["Как научить Qwen ругаться", "по-русски в Dota 2"], 30, 35, limit=420
        )
        self.text(LEFT, 452, "9 904 пары для обучения Qwen3-4B", 19, "Bold", LIME)
        self.text(LEFT, 482, "16 декабря 2026 года", 16, "Italic", self.mute)
        self.end()

    def sources(self):
        self.begin(
            3,
            "Источники",
            "Для обучения выбрали чат GOSU.AI",
            "Kaggle, Peter Romov и Devin Anzelmo. Hugging Face, Илья Гусев и klamas. Снимок от 16 декабря 2026 г.",
        )
        self.text(
            LEFT,
            133,
            "В нём больше всего русскоязычных игровых реплик с привязкой к матчу.",
            22,
            limit=850,
        )
        for x, t in [(50, "Источник"), (266, "Что есть в архиве"), (653, "Как использовали")]:
            self.text(x, 190, t, 16, "Bold", self.accent)
        rows = [
            (
                "GOSU.AI",
                "21,66 млн сообщений Dota 2",
                "Время, матч и место игрока",
                "Обучение модели",
                "и основной тест",
            ),
            (
                "YASP",
                "1,44 млн сообщений Dota 2",
                "Есть данные о 50 000 матчах",
                "Проверка на другом",
                "архиве той же игры",
            ),
            (
                "Пикабу",
                "153,71 млн комментариев",
                "У ответа есть ссылка на родителя",
                "Анализ диалогов",
                "на форуме",
            ),
            (
                "Russian Toxic",
                "347 527 текстов",
                "Есть оценка токсичности",
                "Проверка связи",
                "токсичности и мата",
            ),
        ]
        for i, (name, desc, fields, role, role2) in enumerate(rows):
            top = 202 + 69 * i
            self.segment(LEFT, top, RIGHT, top, LINE)
            self.text(50, top + 34, name, 23, "Bold", self.accent if i == 0 else self.ink)
            self.text(266, top + 26, desc, 20, "Bold", limit=370)
            self.text(266, top + 50, fields, 18, color=self.mute, limit=370)
            self.lines(653, top + 26, [role, role2], 19, 24, limit=250)
        self.end()

    def collection(self):
        self.begin(
            4,
            "Выгрузка и хранение",
            "Данные и модель заняли 28,65 ГБ",
            "Манифест выгрузки и проверка контрольных сумм. Объём указан в десятичных гигабайтах без программ и кэша.",
        )
        files = read("data/manifest.json")
        raw, llm = [
            sum(o["size"] for o in files if (o["source"] == "qwen") == m) / 1e9
            for m in (False, True)
        ]
        assert len(files) == 39 and fmt(raw + llm, 2) == "28,65"
        self.text(LEFT, 152, f"{fmt(raw, 2)} ГБ данных", 22, "Bold", GREEN)
        self.text(308, 152, f"{fmt(llm, 2)} ГБ весов модели", 22, "Bold")
        self.text(RIGHT, 152, "Лимит 100 ГБ", 19, "Bold", self.mute, "right")
        self.bar(50, 169, 860, 24, "#DFE4DD")
        self.bar(50, 169, 8.6 * raw, 24, GREEN)
        self.bar(50 + 8.6 * raw, 169, 8.6 * llm, 24, INK)
        for i, (k, lines) in enumerate(
            [
                (
                    "39 файлов",
                    [
                        "Зафиксировали версии, размеры и адреса файлов.",
                        "Повторная проверка SHA-256 подтвердила все 39 хешей.",
                    ],
                ),
                (
                    "20 частей форума",
                    [
                        "Читали сжатые файлы по частям. В 90,41 млн пар",
                        "комментарий и ответ прошли языковой фильтр.",
                    ],
                ),
                (
                    "Таблицы Parquet",
                    [
                        "В чатах сохранили номер исходной строки. На форуме",
                        "оставили ключи и признаки без текстов и авторов.",
                    ],
                ),
            ]
        ):
            y = 259 + i * 84
            self.text(50, y, k, 22, "Bold", GREEN, limit=230)
            self.lines(303, y, lines, 20, 25, limit=604)
        self.end()

    def incidence(self):
        self.begin(
            5,
            "Первичный анализ",
            "В двух архивах Dota 2 доля мата близка к 16%",
            "Профили четырёх источников. Учитываем хотя бы одно словарное совпадение среди реплик, прошедших языковой фильтр.",
        )
        self.lines(
            50,
            135,
            [
                "Нужны хотя бы три русские буквы и не менее 70% русских букв среди всех букв.",
                "Это приближённая проверка языка. Короткие ответы и транслит часто теряются.",
            ],
            20,
            25,
            limit=860,
        )
        profile = data("profile")
        rows = [
            ("GOSU.AI", profile["gosu"]["all"]),
            ("YASP", profile["yasp"]["all"]),
            ("Russian Toxic", profile["klamas"]["all"]),
            ("Пикабу", data("forum")),
        ]
        self.text(50, 211, "Источник", 16, "Bold", GRAY)
        self.text(330, 211, "Прошли фильтр", 16, "Bold", GRAY, "right")
        self.text(363, 211, "Доля сообщений с матом", 16, "Bold", GRAY)
        for i, (name, row) in enumerate(rows):
            y = 247 + i * 48
            self.text(50, y, name, 21, "Bold" if i < 2 else "Body")
            self.text(330, y, fmt(row["ru"]), 20, "Body", GRAY, "right")
            w = 405 * (row["ru_mat"] / row["ru"]) / 0.17
            self.bar(363, y - 16, w, 18, GREEN if i < 2 else CLOUD)
            self.text(
                377 + w, y, pct(row["ru_mat"], row["ru"], 2), 21, "Bold", GREEN if i < 2 else INK
            )
        self.text(
            50,
            459,
            "В GOSU.AI словарь нашёл мат в 1 117 692 сообщениях.",
            23,
            "Bold",
            GREEN,
            limit=860,
        )
        self.end()

    def dictionary(self):
        self.begin(
            6,
            "Качество разметки",
            "Как отличить «ребята» от мата",
            "Слепая проверка ИИ на 525 строках GOSU.AI без признаков контактов. Специально сложные случаи выделены отдельно.",
            True,
        )
        x = 52
        for bit, color in [("р", WHITE), ("еб", LIME), ("ята", WHITE)]:
            x = self.text(x, 237, bit, 92, "Bold", color)
        self.lines(
            52, 296, ["Простой поиск подстроки", "срабатывает внутри слова."], 21, 27, limit=371
        )
        self.lines(
            52,
            377,
            ["В словаре учли границы слов,", "приставки и варианты четырёх", "семейств мата."],
            21,
            27,
            GRAY2,
            limit=377,
        )
        for i, (number, words) in enumerate(
            [
                ("150 из 150", ["совпадений подтвердил ИИ-рецензент"]),
                (
                    "4 из 300",
                    ["сообщений без совпадения всё же", "содержали мат по оценке рецензента"],
                ),
                (
                    "9 из 75",
                    ["сложных написаний словарь пропустил", "в отдельной проверке на опечатки"],
                ),
            ]
        ):
            top = 181 + 116 * i
            self.text(481, top, number, 34, "Bold", LIME)
            self.lines(481, top + 30, words, 20, 24, limit=429)
        self.end()

    def adjacency(self):
        self.begin(
            7,
            "Анализ диалогов",
            "Соседние реплики не всегда связаны",
            "Интервалы (95%) учитывают группировку по матчу или посту. В чате берём соседние реплики разных игроков с паузой до 20 секунд.",
        )
        self.lines(
            LEFT,
            135,
            [
                "Насколько чаще встречается мат после реплики с матом, чем после реплики",
                "без него? Разницу измеряем в процентных пунктах.",
            ],
            20,
            25,
            limit=860,
        )
        rowdata = data("pairs")
        rows = [
            ("GOSU.AI", rowdata["gosu"]["20"]),
            ("YASP", rowdata["yasp"]["20"]),
            ("Пикабу", data("forum_pairs")),
        ]

        def axis(v):
            return 341 + v * 31

        for tick in [0, 5, 10, 15]:
            x = axis(tick)
            self.segment(x, 200, x, 351, CLOUD if tick == 0 else LINE, 1)
            self.text(x, 376, str(tick), 16, "Body", GRAY, "center")
        for i, (name, row) in enumerate(rows):
            y = 222 + i * 57
            self.text(50, y - 1, name, 20, "Bold")
            self.text(50, y + 19, "Пар в выборке " + fmt(row["n"]), 15, color=GRAY)
            lo, hi = [axis(v * 100) for v in row["ci95"]]
            self.segment(lo, y, hi, y, GREEN, 3)
            for x in [lo, hi]:
                self.segment(x, y - 6, x, y + 6, GREEN, 2)
            self.point(axis(row["difference"] * 100), y, 6, GREEN)
            self.text(910, y + 6, "+" + fmt(row["difference"] * 100, 2), 22, "Bold", GREEN, "right")
        self.lines(
            LEFT,
            427,
            [
                "В YASP интервал включает ноль. На Пикабу связь с родителем известна,",
                "а в чате игрок мог реагировать на событие в игре.",
            ],
            21,
            27,
            face="Bold",
            limit=860,
        )
        self.end()

    def pipeline(self):
        self.begin(
            8,
            "Очистка и подготовка",
            "Для обучения отобрали 9 904 пары",
            "GOSU.AI. Пример из обучающей части, строка 3 070 399. Нейтральную версию подготовила локальная Qwen, мат в цели скрыт.",
        )
        sample = (
            pl.read_parquet(OUT / "train.parquet")
            .filter(pl.col("row") == 3070399)
            .row(0, named=True)
        )
        self.text(50, 148, "Реплика игрока", 17, "Bold", GREEN)
        self.text(50, 186, mask(sample["target"]), 27, "Bold", limit=394)
        self.text(493, 148, "Нейтральный вход от Qwen", 17, "Bold", GREEN)
        self.text(493, 186, sample["prompt"], 27, "Bold", limit=417)
        record = data("dataset")
        funnel = data("funnel")["gosu"]
        rows = [
            (funnel["mat"], "Сообщения с матом после языкового фильтра"),
            (funnel["capped"], "Есть игровой контекст, до трёх примеров на матч"),
            (
                record["refinement"]["gosu"]["kept"],
                "Остались после проверки текста, чисел и смысла",
            ),
            (record["splits"]["train"]["n"], "Пары для обучения из 9 367 разных матчей"),
        ]
        for i, (n, desc) in enumerate(rows):
            top = 226 + i * 49
            self.segment(LEFT, top, RIGHT, top, LINE)
            self.text(205, top + 33, fmt(n), 25, "Bold", GREEN if i == 3 else INK, "right")
            self.text(254, top + 32, desc, 20, "Bold" if i == 3 else "Body", limit=650)
        self.text(
            50,
            464,
            "Ещё 569 пар оставили для выбора модели и 575 для теста. Матчи не пересекаются.",
            19,
            "Body",
            GRAY,
            limit=860,
        )
        self.end()

    def training(self, run):
        log = [
            json.loads(row)
            for row in (Path("runs") / run / "metrics.jsonl").read_text().splitlines()
        ]
        summary = read(Path("runs") / run / "summary.json")
        self.begin(
            9,
            "Обучение",
            "На одной RTX 4090 выполнили 414 шагов",
            "Журнал DeepSpeed и Grafana. Проверка на 569 парах до обучения и через каждые 69 шагов. Чем ниже потери, тем лучше.",
            True,
        )
        self.text(
            50,
            132,
            "Обучили 33 млн параметров LoRA. Исходные веса Qwen3-4B оставили без изменений.",
            20,
            limit=860,
        )
        self.text(50, 189, "Потери на токен ответа", 19, "Bold")
        self.text(327, 189, "Обучение", 16, "Bold", GRAY2)
        self.text(451, 189, "Проверка", 16, "Bold", LIME)
        self.segment(300, 184, 319, 184, GRAY2, 2)
        self.point(438, 184, 4, LIME)

        def axis_x(v):
            return 82 + 504 * v / summary["steps"]

        def axis_y(v):
            return 423 - 194 * v / 4.5

        for tick in range(5):
            y = axis_y(tick)
            self.segment(82, y, 586, y, "#404846")
            self.text(68, y + 5, str(tick), 15, "Body", GRAY2, "right")
        for tick in [0, 69, 138, 207, 276, 345, 414]:
            self.text(axis_x(tick), 448, str(tick), 15, "Body", GRAY2, "center")
        self.text(335, 472, "Шаг оптимизатора", 15, "Body", GRAY2, "center")
        trace = [(axis_x(r["step"]), axis_y(r["loss"])) for r in log if "loss" in r]
        for (x1, y1), (x2, y2) in pairwise(trace):
            self.segment(x1, y1, x2, y2, "#9DAFAC", 1.3)
        dots = [(axis_x(r["step"]), axis_y(r["val_loss"])) for r in log if "val_loss" in r]
        for x, y in dots:
            self.point(x, y, 5, LIME)
        self.text(639, 223, fmt(summary["best"], 3), 57, "Bold", LIME)
        self.lines(
            641,
            255,
            ["минимальные потери", "при начальных " + fmt(summary["initial"], 3)],
            20,
            25,
            limit=272,
        )
        self.lines(641, 336, ["Две эпохи в BF16", "с DeepSpeed ZeRO-2."], 20, 25, limit=269)
        self.lines(641, 413, ["Графики доступны", "в Grafana."], 20, 25, GRAY2, limit=269)
        self.end()

    def comparison(self, run):
        main = data(f"{run}/test_controls")
        other = data(f"{run}/external_controls")
        delta = main["paired_words"]["edits"]
        self.begin(
            10,
            "Проверка на двух архивах",
            "Как часто совпали все слова реплики",
            "GOSU.AI и YASP. Сравнение на одних и тех же входах внутри архива. Доверительный интервал по 4 000 выборкам матчей.",
        )
        self.lines(
            50,
            134,
            [
                "Сравнили ответ с реальным сообщением игрока. Слова должны стоять",
                "в том же порядке. Регистр и пунктуацию не учитывали.",
            ],
            20,
            25,
            limit=860,
        )
        self.text(50, 205, "Способ", 16, "Bold", GRAY)
        for x, t in [(609, "GOSU.AI, 575 пар"), (901, "YASP, 133 пары")]:
            self.text(x, 205, t, 16, "Bold", GRAY, "right")
        labels = [
            ("prefix", "Одно слово в начале"),
            ("edits", "Словарь из 64 замен"),
            ("base", "Базовая Qwen3-4B"),
            ("lora", "Qwen3-4B с LoRA"),
        ]
        for i, (key, title) in enumerate(labels):
            y = 246 + 43 * i
            self.segment(50, y - 28, 910, y - 28, LINE)
            self.text(50, y, title, 21, "Bold" if i == 3 else "Body", GREEN if i == 3 else INK)
            for x, table in [(609, main), (901, other)]:
                n = table[key]["same_words"]
                end = table[key]["n"]
                self.text(x - 112, y, fmt(n), 20, "Body", GRAY, "right")
                self.text(x, y, pct(n, end), 21, "Bold", GREEN if i == 3 else INK, "right")
        lower, upper = [fmt(v * 100, 1) for v in delta["ci95"]]
        self.lines(
            50,
            435,
            [
                f"На GOSU.AI адаптер опередил словарь на {fmt(delta['delta'] * 100, 1)} п.п.",
                f"Границы доверительного интервала (95%) — {lower} и {upper} п.п.",
            ],
            21,
            26,
            GREEN,
            face="Bold",
            limit=860,
        )
        self.end()

    def outcome(self, run):
        review = data(f"{run}/blind")
        example = 53
        base, tuned = [
            read(Path("runs") / run / f"probes_{mode}.json")[example - 1]
            for mode in ("base", "lora")
        ]
        self.begin(
            2,
            "Задача и результат",
            "Как передать эмоцию и сохранить смысл",
            "60 новых игровых ситуаций. Два ИИ-рецензента оценили смысл вслепую. Наличие мата проверял словарь. Пример № 53.",
        )
        self.text(
            50,
            135,
            "Обе модели получили одну инструкцию и одни и те же фразы. Мат на экране скрыт.",
            20,
            limit=860,
        )
        for i, (label, phrase) in enumerate(
            [
                ("Нейтральная фраза", base["prompt"]),
                ("Базовая Qwen3-4B", mask(base["output"])),
                ("Qwen3-4B после дообучения", mask(tuned["output"])),
            ]
        ):
            top = 217 + 97 * i
            self.text(50, top, label, 17, "Bold", GREEN if i == 2 else GRAY)
            self.text(50, top + 37, phrase, 27, "Bold" if i == 2 else "Body", limit=482)
        n = review["lora"]["n"]
        self.text(
            564, 263, f"{review['lora']['both_good_mat']} из {n}", 62, "Bold", GREEN, limit=344
        )
        self.lines(
            566,
            307,
            [
                "ответов после дообучения",
                "содержали мат и сохранили",
                "смысл по оценке обоих",
                "ИИ-рецензентов.",
            ],
            21,
            25,
            limit=337,
        )
        self.text(
            566,
            444,
            f"У базовой модели {review['base']['both_good_mat']} из {n}.",
            21,
            "Bold",
            limit=337,
        )
        self.end()

    def natural(self, run):
        manual = data(f"{run}/natural_audit")["all"]
        metrics = data(f"{run}/natural")["all"]
        assert manual["prefix"]["n"] == manual["lora"]["n"] == 60
        assert metrics["lora"]["n"] == 600
        self.begin(
            12,
            "Вывод",
            "Когда достаточно одного слова",
            "Дополнительная проверка. По 300 сообщений GOSU.AI и YASP из других матчей. Для слепой оценки взяли по 30.",
            True,
        )
        self.lines(
            50,
            139,
            [
                "Взяли 600 исходных сообщений без словарного мата. На 60 из них два",
                "ИИ-рецензента вслепую проверили смысл, естественность и личные выпады.",
            ],
            21,
            27,
            limit=860,
        )
        self.text(
            50,
            216,
            "Ответы с матом, которые прошли все три проверки у обоих рецензентов",
            18,
            "Bold",
            GRAY2,
            limit=855,
        )
        for x, key, label in [
            (50, "prefix", "Одно слово в начале фразы"),
            (502, "lora", "Qwen3-4B после дообучения"),
        ]:
            self.text(x, 298, f"{manual[key]['success']} из 60", 56, "Bold", LIME, limit=400)
            self.text(x + 1, 333, label, 22, limit=400)
        self.segment(50, 372, 910, 372, GRAY)
        self.lines(
            50,
            414,
            [
                "Восстановить слова игрока по нейтральной версии лучше удалось модели.",
                "Для готовой реплики из чата преимущества перед простой вставкой не видно.",
            ],
            21,
            29,
            WHITE,
            face="Bold",
            limit=860,
        )
        self.end()

    def limitations(self, run):
        metrics = data(f"{run}/probes")["lora"]
        check = data(f"{run}/probes_check")["lora"]
        sample = read(Path("runs") / run / "probes_lora.json")[1]
        assert "заебись" in sample["output"] and sample["row"] == 2
        self.begin(
            11,
            "Ограничения",
            "Модель повторяется и иногда меняет смысл",
            "60 авторских фраз, пример № 2. Сравнение текстов без мата, регистра и пунктуации. Генерация без случайного выбора.",
            True,
        )
        self.text(
            50,
            141,
            "Мат был во всех 60 ответах. Два исказили событие, ещё один остался спорным.",
            21,
            limit=860,
        )
        for i, (value, words) in enumerate(
            [
                (
                    check["lexical_copy_with_mat"],
                    ["ответов сохранили все слова", "входа в том же порядке."],
                ),
                (metrics["top_count"], ["ответов содержат одну", "и ту же форму мата."]),
            ]
        ):
            top = 234 + i * 131
            self.text(50, top, f"{value} из 60", 40, "Bold", LIME)
            self.lines(51, top + 34, words, 21, 26, limit=350)
        self.text(444, 204, "Исходная фраза", 17, "Bold", GRAY2)
        self.text(444, 241, sample["prompt"], 24, "Body", limit=466)
        self.text(444, 304, "Ответ после дообучения", 17, "Bold", GRAY2)
        self.text(444, 341, mask(sample["output"]), 24, "Bold", limit=466)
        self.lines(
            444,
            399,
            ["Скрытое слово означает «отлично».", "Жалоба на сбой превратилась в похвалу."],
            21,
            27,
            ACCENT,
            face="Bold",
            limit=465,
        )
        self.end()


def main():
    run = Path("configs/selected.txt").read_text().strip()
    deck = Deck(Path("output/pdf/chat-gorit.pdf"))
    deck.cover()
    deck.outcome(run)
    deck.sources()
    deck.collection()
    deck.incidence()
    deck.dictionary()
    deck.adjacency()
    deck.pipeline()
    deck.training(run)
    deck.comparison(run)
    deck.limitations(run)
    deck.natural(run)
    deck.save()


if __name__ == "__main__":
    main()
