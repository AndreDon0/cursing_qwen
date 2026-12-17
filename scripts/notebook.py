"""Rebuild and execute the classroom EDA notebook using this project's uv kernel."""

import json
import os
import sys
import textwrap
from pathlib import Path

import nbformat as nb
from nbclient import NotebookClient
from nbconvert import HTMLExporter

root = Path.cwd()
if not (root / "data/manifest.json").is_file() or Path(sys.prefix) != root / ".venv":
    raise RuntimeError("Run from project root with uv run python scripts/notebook.py")
cache = root / "tmp/notebook"
cache.mkdir(parents=True, exist_ok=True)
os.environ.update(
    MPLCONFIGDIR=str(cache),
    IPYTHONDIR=str(cache / "ipython"),
    JUPYTER_RUNTIME_DIR=str(cache / "runtime"),
    JUPYTER_PATH=str(cache),
    POLARS_MAX_THREADS="10",
)
kernel = cache / "kernels/cursing"
kernel.mkdir(parents=True, exist_ok=True)
(kernel / "kernel.json").write_text(
    json.dumps(
        {
            "argv": [sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            "display_name": "Cursing (.venv)",
            "language": "python",
        }
    )
)
book = nb.v4.new_notebook(
    metadata={
        "kernelspec": dict(name="python3", language="python", display_name="Python 3.12 · uv")
    }
)


def md(t):
    book.cells.append(nb.v4.new_markdown_cell(textwrap.dedent(t).strip()))


def code(t):
    book.cells.append(nb.v4.new_code_cell(textwrap.dedent(t).strip()))


md("""
# Как ругаются в игровом чате

В архиве GOSU.AI словарь нашёл мат в **1 117 692 из 6 806 550** сообщений с преобладанием русских букв. Доля близка к другой выборке Dota 2, хотя сами выборки сильно различаются по языковому составу. Короткие реплики и одновременные сообщения ограничивают возможность восстановить диалоги.

## Что считаем

Единица анализа — сообщение или комментарий. Для анализа соседства отдельно строим пары. Для обучения нужны другие пары, где вход описывает тот же эпизод, что и выход. Воспроизведение анализа начинается с файлов после сбора и обработки. Команды приведены в [инструкции](RUNBOOK.md), ревизии и хеши — в [манифесте](data/manifest.json). Запускать в окружении проекта из корня.

### Допущения

* Учитываем не менее трёх букв русского алфавита и не менее 70% таких букв среди всех букв. Исключаем строки с і, ї, є, ґ, ў. Короткие ответы, транслит и другие языки на кириллице делают этот критерий приближённым.
* Мат определяем по четырём семействам слов. Грубые слова вне этих семейств сами по себе не дают совпадения. Идентификаторы игроков не объединяем.
* Цифры относятся к архивам. Метка времени в игровом чате отсчитывается относительно старта матча, поэтому отрицательные значения допустимы.
""")
code("""
from pathlib import Path
import json
import duckdb
import polars as pl
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from IPython.display import display

def report(name):
    return json.loads(Path(f'reports/{name}.json').read_text())

db = duckdb.connect(config={'threads': 8, 'memory_limit': '16GB'})
plt.rcParams.update({'figure.figsize': (9.5, 4), 'font.size': 11,
      'axes.spines.right': False, 'axes.spines.top': False,
      'axes.spines.left': False, 'axes.axisbelow': True,
      'axes.titleweight': 'bold', 'axes.titlepad': 16, 'figure.dpi': 110})
blue, orange, grey = '#185a78', '#b84b26', '#637083'
ingest, profile = report('ingest'), report('profile')
forum, adjacent = report('forum'), report('pairs')
checks = report('sensitivity')
""")
md("""
## Источники и проверка выгрузки

[GOSU.AI v2](https://www.kaggle.com/datasets/romovpa/gosuai-dota-2-game-chats) даёт основной корпус.
[Devin Anzelmo / YASP v2](https://www.kaggle.com/datasets/devinanzelmo/dota-2-matches) даёт отдельную игровую выборку.
[Пикабу, Илья Гусев](https://huggingface.co/datasets/IlyaGusev/pikabu) содержит явные ссылки на родителя.
[klamas](https://huggingface.co/datasets/klamas/russian-toxic) помогает сопоставить словарь с меткой токсичности.
""")
code("""
manifest = pl.read_json('data/manifest.json')
assert manifest['path'].n_unique() == len(manifest) == 39
assert manifest['size'].sum() < 100_000_000_000
display(manifest.group_by('source').agg(pl.len().alias('Файлов'),
        pl.col('size').sum().alias('Байт')).sort('source'))

for key in ['gosu', 'yasp']:
    n, matches, blanks, duplicates = db.sql(f'''
        select count(*), count(distinct "match"),
               count(*) filter(where coalesce(trim(text), '')=''),
               count(*) - count(distinct ("match", time, slot, text))
        from 'data/processed/{key}_raw.parquet'
    ''').fetchone()
    a = ingest[key]
    assert (n, matches, duplicates) == (a['rows'], a['matches'], a['non_unique_event'])
    print(f"{key} | {n:,} строк, {matches:,} матчей, {duplicates:,} повторных событий")
    print(f"Пусто после trim в SQL: {blanks:,}. Пробельные символы по Polars: {a['blanks']:,}.")
""")
md("""
В 50 000 матчах YASP было 228 матчей без сообщений. Проверяем, что при соединении не теряются строки чата. В GOSU.AI временные метки 1 574 616 раз подряд совпадают в одном матче. Для частот сохраняем события, а для анализа соседства исключаем пары, если время любого участника неоднозначно.
""")
code("""
n, misses, empty_matches = db.sql('''
    with m as (select "match" as id from 'data/processed/matches.parquet'),
         c as (select "match" as id, "row" as event from 'data/processed/yasp_raw.parquet')
    select count(event), count(*) filter(where m.id is null),
           count(*) filter(where c.id is null)
    from m full join c on m.id=c.id
''').fetchone()
assert (n, misses, empty_matches) == (ingest['yasp']['rows'], 0, 228)
print(f"Соединено {n:,} сообщений. Без матча {misses}. Без чата {empty_matches}.")
""")
md("""
### Как восстановили обсуждения Пикабу

Связь с родителем определяем по ID внутри публикации. Порядок сериализации не гарантирует, что родитель записан первым. Пропущенные ссылки и ответы самому себе оставляем в профиле. Учитываем в парах только известного другого автора при непротиворечивом времени. Тексты и авторов в таблицу признаков не записываем.
""")
code("""
rels = dict(db.sql('''select relation, count(*)
    from read_parquet('data/processed/forum/??.parquet') group by 1''').fetchall())
assert sum(rels.values()) == forum['comments'] == forum['unique_comments']
assert rels[5] == forum['other_authors']
words = ['Верхний уровень', 'Нет родителя', 'Самоссылка или нарушено время',
         'Неизвестен автор', 'Ответ себе', 'Ответ другому автору']
display(pl.DataFrame({'Тип связи':words, 'Комментариев':[rels.get(i,0) for i in range(6)]}))
print(f"Без текста (null) {forum['null_text']:,} из {forum['comments']:,} комментариев.")
print(f"Языковой фильтр прошли обе стороны в {forum['ru_pairs']:,} парах из {rels[5]:,}.")
""")
md("""
## Частота и длина сообщений

Считаем долю внутри каждой выборки с преобладанием русских букв. У форума и игры разная среда общения, длина текстов и отбор участников. Поэтому разница в долях не измеряет влияние игры на поведение человека.
""")
code("""
counts = []
for key, label in [('gosu','GOSU.AI'), ('yasp','YASP'), ('forum','Пикабу')]:
    glob = 'forum/??.parquet' if key == 'forum' else key+'.parquet'
    n, ru, hits = db.sql(f'''select count(*), sum(ru), sum(ru and mat)
        from read_parquet('data/processed/{glob}')''').fetchone()
    saved = forum if key == 'forum' else profile[key]['all']
    assert (n, ru, hits) == (saved['n'], saved['ru'], saved['ru_mat'])
    counts.append({'Источник':label, 'Всего':n, 'Прошли фильтр':ru,
                   'Есть мат':hits, 'Доля, %':round(100*hits/ru,2)})
display(pl.DataFrame(counts))

def bars(labels, shares, title, xlabel):
    fig, ax = plt.subplots(layout='constrained')
    rects = ax.barh(labels, shares, color=blue, height=.56)
    ax.set(title=title, xlabel=xlabel, xlim=(0,max(shares)*1.22))
    ax.invert_yaxis()
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.grid(axis='x', color='#d7e1e4')
    ax.bar_label(rects, labels=[f"{v:.2%}".replace('.',',') for v in shares], padding=6)
    plt.show()

bars([r['Источник'] for r in counts], [r['Есть мат']/r['Прошли фильтр'] for r in counts],
     'Доли в двух архивах Dota 2 близки', 'Сообщения с матом среди прошедших языковой фильтр')
""")
md("""
В GOSU.AI языковой фильтр прошла примерно треть сообщений, в YASP — около 5%. Сравнение по всем строкам дало бы совершенно другую картину. Проверим ещё один возможный источник смещения — длину реплики.
""")
code("""
bands = sorted(checks['gosu']['by_length'], key=lambda x:int(x['band'].rstrip('+').split('-')[0]))
assert sum(b['n'] for b in bands) == counts[0]['Прошли фильтр']
assert sum(b['mat'] for b in bands) == counts[0]['Есть мат']
bars([b['band'] for b in bands], [b['mat']/b['n'] for b in bands],
     'В длинных репликах чаще встречается хотя бы одно совпадение',
     'Доля с матом по числу символов, GOSU.AI после языкового фильтра')
display(pl.DataFrame(bands))
""")
md("""
При переходе от 3–5 к 41 и более символам доля растёт с 8,3% до 32,3%. У длинного сообщения больше возможностей содержать искомое слово. Нельзя заключить, что авторы длинных реплик агрессивнее.
""")
code("""
order = ['before', '0-10', '10-20', '20-30', '30-40', '40+']
fig, ax = plt.subplots(layout='constrained')
for key, label, color, marker in [('gosu','GOSU.AI',blue,'o'), ('yasp','YASP',orange,'s')]:
    phase = {r['phase']: r for r in profile[key]['phase']}
    assert sum(r['n'] for r in phase.values()) == ingest[key]['rows']
    rates = [phase[k]['ru_mat']/phase[k]['ru'] for k in order]
    ax.plot(range(6), rates, color=color, marker=marker, lw=2, label=label)
    print(label, ' | '.join(f'{r:.2%}' for r in rates))
ax.set_xticks(range(6), ['До старта','0–10','10–20','20–30','30–40','40+'])
ax.set(title='Доля сообщений с матом по игровому времени', ylim=(0,.24),
       xlabel='Минуты матча', ylabel='Доля после языкового фильтра')
ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
ax.grid(axis='y', color='#d7e1e4')
ax.legend(frameon=False, loc='lower left')
plt.show()
""")
md("""
В GOSU.AI максимум приходится на 10–20 минут. В последние интервалы попадают только длинные матчи, а в 40+ объединены все оставшиеся минуты. Это сравнение групп сообщений, а не траектория одного игрока.
""")
md("""
## Ошибки разметки

Простой поиск подстрок захватывает слова «тебе» и «ребята». Для более точного фильтра ввели границы слов и ограничили приставки. Проверка 525 перемешанных сообщений выполнена ИИ без показа решений фильтра. Повторно считаем доли по сохранённой разметке. Отдельный набор сложных случаев не подмешиваем к случайным отрицательным примерам.
""")
code("""
audit = pl.read_json('data/audit.json')
assert audit['row'].n_unique() == 525
display(audit.group_by('group').agg(pl.len().alias('Проверено'),
        pl.col('positive').sum().alias('Найден мат')).sort('group'))
d = checks['gosu']['naive']
print(f"Только поиск подстроки: {d['naive_only']:,}. Только строгий словарь: {d['strict_only']:,}.")
klamas = profile['klamas']
for field, title, size in [('crosstab','Весь корпус',347527),
                          ('crosstab_ru','После языкового фильтра',328425)]:
    ct = pl.DataFrame(klamas[field])
    assert ct['len'].sum() == size
    print(title, size)
    tab = ct.pivot(on='mat',index='label',values='len').sort('label')
    display(tab.rename({'label':'Метка','false':'Без мата','true':'С матом'}))
    print("Доля без мата при метке 1", f"{tab['false'][1]/(tab['true'][1]+tab['false'][1]):.2%}")
assert sum(x['len'] for x in klamas['blanks_by_label']) == 13583
""")
md("""
ИИ-рецензент подтвердил все 150 проверенных совпадений. В 300 случайных сообщениях без совпадения он обнаружил четыре пропуска. Среди 75 специально сложных примеров их девять. По такой проверке нельзя напрямую судить о полноте детектора.

В klamas трактуем метку 1 (positive) как наличие токсичности. В полном корпусе 45 637 из 74 039 таких строк без словарного совпадения. Среди 13 583 пустых после нормализации строк есть даже 1 912 с меткой 1. После языкового фильтра среди 71 362 текстов с меткой 1 по-прежнему больше половины без мата. Для обучения выбираем слова по форме.
""")
md("""
## Как связаны соседние реплики

Для Dota нужны соседние сообщения разных слотов в одном матче, без контактов, с разным текстом и однозначным временем. Оба проходят языковой фильтр. На форуме используем явный идентификатор родителя внутри одного поста и разных авторов. Пара в чате может быть совпадением.
""")
code("""
for label, d in [('GOSU.AI',adjacent['gosu']['20']), ('YASP',adjacent['yasp']['20']),
                 ('Пикабу',report('forum_pairs'))]:
    assert d['prior']+d['no_prior']==d['n']
    assert np.isclose(d['after_mat']/d['prior']-d['after_clean']/d['no_prior'],d['difference'])
    lo, hi = np.array(d['ci95'])*100
    print(f"{label} | {d['n']:,} пар | {d['p0']:.2%} → {d['p1']:.2%} | "
          f"разница {100*d['difference']:+.2f} п.п., 95% ДИ [{lo:.2f}, {hi:.2f}]")
assert forum['unique_comments']==forum['n']
assert forum['unique_posts']==forum['posts']
assert forum['ru_pairs']==report('forum_pairs')['n']
""")
md("""
Первое значение — доля совпадений после реплики без мата. Второе — после реплики с матом. Интервалы учитывают зависимость внутри матча или поста. Для YASP интервал включает ноль. Проверяем, меняется ли оценка при смене временного окна.
""")
code("""
windows = [5,10,20,30,60]
series = [adjacent['gosu'][str(i)] for i in windows]
d = np.array([s['difference'] for s in series])*100
bounds = np.array([s['ci95'] for s in series])*100
fig, ax = plt.subplots(layout='constrained')
ax.errorbar(windows, d, yerr=np.vstack([d-bounds[:,0],bounds[:,1]-d]),
            color=blue, capsize=5, marker='o', lw=2)
ax.set(title='Разница долей зависит от допустимой паузы между сообщениями',
       xlabel='Максимальная пауза, секунд', ylabel='Разница, п.п. с 95% ДИ',
       xticks=windows, ylim=(0, max(bounds[:,1])*1.15))
ax.grid(axis='y', color='#d7e1e4')
plt.show()
for parity in ['0','1']:
    group=checks['gosu']['adjacency'][parity]
    print(f"Непересекающиеся пары, набор {parity}: {group['n']:,}, "
          f"общая разница {group['difference']*100:+.2f} п.п., "
          f"средняя внутри матчей с обоими типами {group['within']*100:+.2f} п.п.")
""")
md("""
## Вывод для модели

При окне 20 секунд в GOSU.AI общая разница составляет +2,39 п.п. Если брать непересекающиеся пары и давать одинаковый вес каждому матчу с обоими типами предшествующих сообщений, разница близка к нулю или отрицательна. Меняются состав групп и веса. Связь между сообщениями не доказывает, что мат передаётся от игрока к игроку.

Для задачи перефразирования соседство слишком ненадёжно. Поэтому локальная Qwen готовит нейтральное описание, а целевая фраза остаётся реальной игровой репликой после нормализации. Сводка отбора приведена в [воронке](reports/funnel.json). Спецификация фильтра находится в [lexicon.py](cursing/lexicon.py), расчёт пар и интервалов — в [pairs.py](cursing/pairs.py).
""")
md("""
## Что осталось после отбора

В двух пробных запусках Qwen готовила вход по исходной реплике. Во второй инструкции стало больше примеров с разными семействами слов, размер пакета также изменился с 80 на 96. Для ретроспективного сравнения берём 240 общих строк из обучающей части. К обеим версиям применяем одни и те же первичные правила до удаления повторов.
""")
code("""
pilots = report('pilots')
assert pilots['matched'] == dict(n=240, gained=59, lost=24, both=49)
rows = []
for k, lab in [('first','Первая'),('second','Вторая')]:
    t = pilots[k]['counts']
    assert sum(t.values()) == 240
    rows.append({'Версия':lab, 'Прошли':t['ok'], 'Пропуск':t['teacher_skip'],
       'Грубость или стоп-слово':t['not_neutral'],
       'Ведущее семейство, %':round(100*max(pilots[k]['families'].values())/t['ok'],1)})
display(pl.DataFrame(rows))
""")
md("""
Во втором запуске первичную проверку прошли 108 пар вместо 73. Выигрыш составил 59 новых случаев при потере 24. Встречается больше входов со стоп-словами, зато реже отбрасываются целые группы реплик. Выбрана вторая конфигурация. Вклад одной только инструкции эксперимент не отделяет.

Далее работаем со всей выборкой GOSU.AI. Берём от 4 до 17 слов и хотя бы один термин игры для контекста. Для разделения на части хешируем номер матча. При проверке нейтрального варианта сравниваем числа, игровые слова и лицо говорящего. Проверяем каждую принятую пару вторым запросом Qwen и исключаем далёкие пересказы.
""")
code("""
funnel, data, integrity = report('funnel')['gosu'], report('dataset'), report('integrity')
too_short = db.sql('''select count(*) from 'data/processed/gosu.parquet'
    where ru and mat and words < 4''').fetchone()[0]
print(f"Короче четырёх слов {too_short:,} из {funnel['mat']:,} ({too_short/funnel['mat']:.2%}).")
review = sum(i['len'] for i in data['quality_review'] if i['source']=='gosu' and i['decision']==1)
stages = [('Все сообщения',funnel['messages']), ('После языкового фильтра',funnel['ru']),
          ('Словарный мат',funnel['mat']), ('Длина, формат и контакты',funnel['quality']),
          ('Без явных личных выпадов',funnel['no_personal_markers']),
          ('Одна разрешённая форма',funnel['expressive']),
          ('Есть игровой термин',funnel['allowed_marker']), ('Без повторов',funnel['unique']),
          ('Не более трёх на матч',funnel['capped']),
          ('Есть нейтральный вариант',data['decisions']['gosu']['ok']),
          ('Одобрены локальной Qwen',review), ('После финальных фильтров',data['refinement']['gosu']['kept'])]
values = [v for k,v in stages]
assert all(a>=b for a,b in zip(values,values[1:]))
assert values[-1] == sum(data['splits'][n]['n'] for n in ('train','valid','test'))
display(pl.DataFrame({'Шаг':[k for k,v in stages], 'Осталось':values,
    'Убрано на шаге':[0]+[a-b for a,b in zip(values,values[1:])]}))
print(f"Сохранилось {values[-1]/funnel['mat']:.2%} сообщений с совпадением.")
""")
code("""
splits = []
for name, s in integrity['splits'].items():
    df = pl.read_parquet('data/processed/'+name+'.parquet')
    assert len(df) == s['rows'] == s['unique_targets'] == s['unique_prompts']
    assert s['overlap_probes'] == 0
    splits.append({'Часть':name,'Строк':len(df),'Матчей':df['match'].n_unique(),
                   'Форм мата':df['marker'].n_unique(), 'Максимум на матч':s['max_per_match']})
assert all(not any(c.values()) for c in integrity['overlap'].values())
assert all(not c['mismatch'] for c in integrity['lineage'].values())
display(pl.DataFrame(splits))
print('Точных пересечений по ключу матча внутри источника, входу или ответу нет.')
""")
md("""
### Проверка сохранения смысла

Другой ИИ-рецензент просмотрел 150 перемешанных пар из обучающей части, одобренных Qwen. Он не видел решения последних фильтров. Сравниваем 100 сохранённых и 50 исключённых примеров. При оценке учитывались событие, действующее лицо, грубость на входе и адресность ругательства. Опечатки и изменение эмоциональности допускались.
""")
code("""
judgments = report('pair_audit')
fig, ax = plt.subplots(figsize=(9.5,3.0), layout='constrained')
left = np.zeros(2)
for mark, label, color in [('G','Смысл сохранён',blue), ('U','Неясно',grey), ('B','Явная проблема',orange)]:
    parts = np.array([judgments[k][mark]/sum(judgments[k].values()) for k in ['kept','removed']])
    rects = ax.barh(['Оставили (100)','Исключили (50)'], parts, left=left,
                    color=color, height=.54, label=label)
    ax.bar_label(rects, labels=[f"{v:.0%}" for v in parts], label_type='center',
                 color='white', fontweight='bold')
    left += parts
assert np.allclose(left, 1)
ax.set(xlim=(0,1), title='В отобранных парах реже встречаются явные ошибки')
ax.invert_yaxis()
ax.set_xticks([])
ax.spines['bottom'].set_visible(False)
ax.legend(loc='upper center', bbox_to_anchor=(.5,.04), ncol=3, frameon=False)
plt.show()
""")
md("""
В 7 из 100 оставленных примеров рецензент увидел явные проблемы, ещё 17 неоднозначны. Среди исключённых 13 из 50 оказались удачными. Это две разные группы после первой проверки. Объединять их без весов нельзя. Полученная оценка не заменяет разметку несколькими людьми.

Фильтры поменяли состав лексики. Например, одно из четырёх семейств встречалось в 11,46% исходных реплик со словарным матом, а в обучении занимает 1,44%. В исходной реплике могли сочетаться несколько семейств. Модель учится узкому стилю коротких игровых реакций. Дополнительную проверку на 60 самостоятельно составленных фразах разбираем в [отчёте](REPORT.md).
""")
for i, cell in enumerate(book.cells):
    cell.id = f"eda-{i:02d}"
nb.validate(book)
NotebookClient(book, timeout=240, kernel_name="cursing", record_timing=False).execute(cwd=str(root))
nb.validate(book)
nb.write(book, "analysis.ipynb")
html, _ = HTMLExporter(template_name="lab").from_notebook_node(book)
(cache / "analysis.html").write_text(html)
print(
    f"{len(book.cells)} cells, {sum('image/png' in o.get('data', {}) for c in book.cells for o in c.get('outputs', []))} figures"
)
