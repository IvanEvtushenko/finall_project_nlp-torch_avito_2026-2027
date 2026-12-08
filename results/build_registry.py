"""Собирает results/experiments.csv из файлов на диске. Каждое число читается из файла-источника."""
import csv
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEAM = ROOT.parent / "final_project_team_strict/strict_compare"   # пересчёт моделей команды, лежит рядом с репозиторием
TEAM_REL = "../final_project_team_strict/strict_compare"
OUT, OUTF = ROOT / "scratch/geo/out", ROOT / "scratch/geo/out_full"
N = {"V8": 140438, "V": 200000, "E16": 269481, "T3": 269481, "TEST": 200000}

COLS = ["id", "epoch", "group", "hypothesis", "variant", "model", "seeds", "seed_agg", "trees", "window", "n",
        "train_rows", "n_cols", "metric", "auc", "base_auc", "delta", "decision", "rules", "script", "source", "note"]
rows = []

PRE, STRICT = "до правил", "строгая"
MEAN, AVG, ONE = "среднее AUC сидов", "AUC среднего прогноза", "один сид"
CLICK, ADV = "AUC клика", "AUC различения выборок"
OK = "да"
REQ = "нет: размер своего запроса (строки той же минуты)"
OKD = "да (проверки audit2.py)"


def j(p):
    return json.loads(Path(p).read_text())


def rel(p):
    p = Path(p)
    try:
        return str(p.relative_to(ROOT))
    except ValueError:
        return TEAM_REL + "/" + str(p.relative_to(TEAM))


def add(**kw):
    r = {c: "" for c in COLS}
    r.update(kw)
    r.setdefault("metric", CLICK)
    if not r["metric"]:
        r["metric"] = CLICK
    if r["window"] and not r["n"]:
        r["n"] = N[r["window"]]
    for k in ("auc", "base_auc"):
        if r[k] != "":
            r[k] = round(float(r[k]), 5)
    if r["auc"] != "" and r["base_auc"] != "":
        r["delta"] = round(r["auc"] - r["base_auc"], 5)
    rows.append(r)
    return r["auc"]


def epochs_word(k):
    return f"{k} эпохи" if int(k) in (2, 3, 4) else f"{k} эпох"


def peak(curve):
    k, v = max(((int(k), float(v)) for k, v in curve.items()), key=lambda x: x[1])
    return v, k


def mean_curve(curves):
    return {k: sum(c[k] for c in curves) / len(curves) for k in curves[0]}


# ======================================================================== ДО ПРАВИЛ
# 1. Геометрия меток (exp_h1), LightGBM, 1 сид, V
h1 = j(OUT / "exp_h1.json")
src = rel(OUT / "exp_h1.json")
b, bt = peak(h1["stand/release"])
H1 = {"stand/release": ("блоки стенда, метка открывается следующей сессией устройства", "база"),
      "stand/full": ("блоки стенда, все метки до начала блока (геометрия test)", "справочно"),
      "b8/release": ("8-часовые блоки, метка открывается следующей сессией", "справочно"),
      "b8/full": ("8-часовые блоки, все метки до начала блока (геометрия test)", "взяли")}
for key, (var, dec) in H1.items():
    a, t = peak(h1[key])
    add(epoch=PRE, group="Геометрия меток обучающих строк",
        hypothesis="Обучающие строки надо считать в геометрии test: все метки до начала блока, а не открытые следующей сессией",
        variant=var, model="LightGBM", seeds=1, seed_agg=ONE, trees=t, window="V", auc=a,
        base_auc="" if key == "stand/release" else b, decision=dec, rules=REQ, script="scratch/geo/exp_h1.py",
        source=f"{src} [{key}]", note="деревья — пик кривой на том же окне")

# 2. Семейства признаков (exp2), LightGBM, 1 сид, V и T3
e2 = j(OUT / "exp2.json")
src = rel(OUT / "exp2.json")
E2 = {"base": ("база A+S+L: поля строки, лента показов, метки прошлого", "база", 169),
      "+hist": ("+ выданная история (H)", "взяли", 204),
      "+ctx": ("+ контекст сессии и запроса (ctx)", "не взяли", 197),
      "+hist+ctx": ("+ история и контекст", "не взяли", 232)}
E2_TR = {"V": 995748, "T3": 729270}
for fold in ("V", "T3"):
    b, _ = peak(e2[f"base/{fold}"])
    for key, (var, dec, nc) in E2.items():
        a, t = peak(e2[f"{key}/{fold}"])
        add(epoch=PRE, group="Семейства признаков", hypothesis="Выданная история и контекст сессии добавляют сигнал поверх ленты и меток",
            variant=var, model="LightGBM", seeds=1, seed_agg=ONE, trees=t, window=fold, train_rows=E2_TR[fold], n_cols=nc,
            auc=a, base_auc="" if key == "base" else b, decision=dec, rules=REQ, script="scratch/geo/exp2.py",
            source=f"{src} [{key}/{fold}]", note="деревья — пик кривой на том же окне")

# 3. Граф совместных просмотров (exp_graph), LightGBM
g = j(OUT / "exp_graph.json")
src = rel(OUT / "exp_graph.json")
GR = [("+graph", "+ граф целиком (13 колонок)", "не взяли", 0),
      ("+graph_pers", "+ часть графа про устройство", "не взяли", 0),
      ("+graph_item", "+ часть графа про объявление (6 колонок)", "взяли", 0),
      ("+graph_item_norm", "+ часть про объявление, нормированная", "не взяли", 0),
      ("+clk", "+ граф совместных кликов", "не взяли", 0),
      ("+graph_pop", "+ только популярность в графе (часть graph_item)", "справочно", 0),
      ("+graph_nb", "+ только соседи в графе (часть graph_item)", "справочно", 0)]
for fold in ("V", "T3"):
    if fold == "V":
        b, bt = peak(g["base/V"]["curve"])
        add(epoch=PRE, group="Граф совместных просмотров", hypothesis="Граф «устройства смотрели одно и то же» даёт сигнал об объявлении и устройстве",
            variant="база A+S+L+H", model="LightGBM", seeds=1, seed_agg=ONE, trees=bt, window=fold, train_rows=E2_TR[fold],
            n_cols=g["base/V"]["ncol"], auc=b, decision="база", rules=REQ, script="scratch/geo/exp_graph.py",
            source=f"{src} [base/V]", note="деревья — пик кривой на том же окне")
    else:
        b, bt = peak(e2["+hist/T3"])
        add(epoch=PRE, group="Граф совместных просмотров", hypothesis="Граф «устройства смотрели одно и то же» даёт сигнал об объявлении и устройстве",
            variant="база A+S+L+H", model="LightGBM", seeds=1, seed_agg=ONE, trees=bt, window=fold, train_rows=E2_TR[fold],
            n_cols=204, auc=b, decision="база", rules=REQ, script="scratch/geo/exp2.py",
            source=f"{rel(OUT / 'exp2.json')} [+hist/T3]",
            note="база T3 с сидом 0 в exp_graph.json не сохранилась; это тот же набор A+S+L+H из exp2 (на V кривые совпадают); деревья — пик кривой")
    for key, var, dec, _ in GR:
        r = g[f"{key}/{fold}"]
        a, t = peak(r["curve"])
        add(epoch=PRE, group="Граф совместных просмотров", hypothesis="Граф «устройства смотрели одно и то же» даёт сигнал об объявлении и устройстве",
            variant=var, model="LightGBM", seeds=1, seed_agg=ONE, trees=t, window=fold, train_rows=E2_TR[fold], n_cols=r["ncol"],
            auc=a, base_auc=b, decision=dec, rules=REQ, script="scratch/geo/exp_graph.py", source=f"{src} [{key}/{fold}]",
            note="деревья — пик кривой на том же окне")
# повтор с сидом 1
for fold in ("V", "T3"):
    rb = g[f"base/{fold}/s1"]
    b, bt = peak(rb["curve"])
    add(epoch=PRE, group="Граф совместных просмотров", hypothesis="Прирост части графа про объявление держится при другом сиде",
        variant="база A+S+L+H, сид 1", model="LightGBM", seeds=1, seed_agg=ONE, trees=bt, window=fold, train_rows=E2_TR[fold],
        n_cols=rb["ncol"], auc=b, decision="база", rules=REQ, script="scratch/geo/exp_graph.py", source=f"{src} [base/{fold}/s1]",
        note="деревья — пик кривой на том же окне")
    r = g[f"+graph_item/{fold}/s1"]
    a, t = peak(r["curve"])
    add(epoch=PRE, group="Граф совместных просмотров", hypothesis="Прирост части графа про объявление держится при другом сиде",
        variant="+ часть графа про объявление, сид 1", model="LightGBM", seeds=1, seed_agg=ONE, trees=t, window=fold,
        train_rows=E2_TR[fold], n_cols=r["ncol"], auc=a, base_auc=b, decision="справочно", rules=REQ,
        script="scratch/geo/exp_graph.py", source=f"{src} [+graph_item/{fold}/s1]", note="деревья — пик кривой на том же окне")

# 4. Учитель, регуляризация, дрейфующие колонки (exp3) поверх A+S+L+H; база — exp2 +hist
e3 = j(OUT / "exp3.json")
src = rel(OUT / "exp3.json")
E3 = {"T": ("+ учитель: оценка клика прошлых строк по их продолжению (обучен на всех метках)", "не взяли", 234,
            "учитель видел метки проверочного окна, прирост оказался утечкой (см. группу «Проверка учителя на утечку»)"),
      "nodrift": ("− lab_hours, lab_prior (колонки, зависящие от номера блока)", "взяли", 202, "колонки убраны из стенда (harness.DROP)"),
      "reg": ("сильнее регуляризованный LightGBM", "справочно", 204, ""),
      "T_reg": ("учитель + регуляризованный LightGBM", "не взяли", 232, "учитель видел метки проверочного окна"),
      "T_xt": ("учитель + extra trees", "не взяли", 232, "учитель видел метки проверочного окна")}
for fold in ("V", "T3"):
    b, _ = peak(e2[f"+hist/{fold}"])
    for key, (var, dec, nc, nt) in E3.items():
        a, t = peak(e3[f"{key}/{fold}"])
        rules = "нет: учитель обучен на метках проверочного окна; размер своего запроса" if key.startswith("T") else REQ
        add(epoch=PRE, group="Учитель, регуляризация, дрейф", hypothesis="Поверх A+S+L+H помогают учитель, регуляризация и удаление колонок, зависящих от номера блока",
            variant=var, model="LightGBM", seeds=1, seed_agg=ONE, trees=t, window=fold, train_rows=E2_TR[fold], n_cols=nc,
            auc=a, base_auc=b, decision=dec, rules=rules, script="scratch/geo/exp3.py", source=f"{src} [{key}/{fold}]",
            note=("база — A+S+L+H из exp2.json; деревья — пик кривой" + ("; " + nt if nt else "")))

# 5. Профиль интереса устройства (exp_interest), XGBoost 2 сида
ei = j(OUT / "exp_interest.json")
src = rel(OUT / "exp_interest.json")
EI = {"base": "база A+S+L+H+T + 6 колонок графа про объявление", "+all": "+ профиль интереса целиком",
      "+clk": "+ близость к кликнутым объявлениям", "+tp": "+ близость к показанным с затуханием",
      "+seen": "+ близость к просмотренным"}
for fold in ("V", "T3"):
    bm = {k: (ei[f"base/{fold}/s0"][k] + ei[f"base/{fold}/s1"][k]) / 2 for k in ("auc300", "auc500")}
    b, bt = max(((bm["auc300"], 300), (bm["auc500"], 500)))
    for key, var in EI.items():
        m = {k: (ei[f"{key}/{fold}/s0"][k] + ei[f"{key}/{fold}/s1"][k]) / 2 for k in ("auc300", "auc500")}
        a, t = max(((m["auc300"], 300), (m["auc500"], 500)))
        add(epoch=PRE, group="Профиль интереса устройства", hypothesis="Близость кандидата к тому, что устройство кликало и смотрело, по векторам текста и фото",
            variant=var, model="XGBoost", seeds=2, seed_agg=MEAN, trees=t, window=fold, n_cols=ei[f"{key}/{fold}/s0"]["ncol"],
            auc=a, base_auc="" if key == "base" else b, decision="база" if key == "base" else "не взяли",
            rules="нет: учитель обучен на метках проверочного окна; размер своего запроса", script="scratch/geo/exp_interest.py",
            source=f"{src} [{key}/{fold}/s0,s1]", note="деревья — лучшее из 300 и 500 на том же окне")

# 6. Проверка учителя на утечку (exp_strict), XGBoost 2 сида
es = j(OUT / "exp_strict.json")
src = rel(OUT / "exp_strict.json")
for fold in ("V", "T3"):
    b, bt = peak(mean_curve(es[f"учитель на всех метках/{fold}"]))
    add(epoch=PRE, group="Проверка учителя на утечку", hypothesis="Прирост от учителя был утечкой: учитель видел метки проверочного окна у других устройств",
        variant="учитель на всех метках train и val", model="XGBoost", seeds=2, seed_agg=MEAN, trees=bt, window=fold, auc=b,
        decision="не взяли", rules="нет: учитель обучен на метках проверочного окна; размер своего запроса",
        script="scratch/geo/exp_strict.py", source=f"{src} [учитель на всех метках/{fold}]",
        note="деревья — пик средней кривой на том же окне")
    a, t = peak(mean_curve(es[f"учитель на метках до окна/{fold}"]))
    add(epoch=PRE, group="Проверка учителя на утечку", hypothesis="Прирост от учителя был утечкой: учитель видел метки проверочного окна у других устройств",
        variant="учитель только на метках до начала окна", model="XGBoost", seeds=2, seed_agg=MEAN, trees=t, window=fold, auc=a,
        base_auc=b, decision="не взяли", rules=REQ, script="scratch/geo/exp_strict.py",
        source=f"{src} [учитель на метках до окна/{fold}]", note="база — учитель на всех метках; деревья — пик средней кривой")

# 7. Потолок (exp_oracle), XGBoost 1 сид, 500 деревьев
eo = j(OUT / "exp_oracle.json")
src = rel(OUT / "exp_oracle.json")
EO = {"метки до текущей минуты": "метки всех ключей до текущей минуты, без учителя",
      "метки до текущей минуты + учитель": "метки всех ключей до текущей минуты, с учителем",
      "метки до минуты только у объявления": "метки до минуты только у объявления (с учителем)",
      "метки до минуты только у устройства": "метки до минуты только у устройства (с учителем)",
      "только ключ u": "только ключ устройство (с учителем)",
      "только ключ ui": "только ключ устройство × объявление (с учителем)",
      "только uc, us, ub": "только устройство × категория, сессия, бренд (с учителем)"}
for fold in ("V", "T3"):
    b, _ = peak(eo[f"метки до текущей минуты + учитель/{fold}"])
    for key, var in EO.items():
        a, t = peak(eo[f"{key}/{fold}"])
        per_key = key not in ("метки до текущей минуты", "метки до текущей минуты + учитель")
        add(epoch=PRE, group="Потолок: метки внутри окна", hypothesis="Сколько дали бы клики внутри текущего 8-часового окна и какой ключ несёт этот запас",
            variant=var, model="XGBoost", seeds=1, seed_agg=ONE, trees=t, window=fold, auc=a, base_auc=b if per_key else "",
            decision="справочно", rules="нет: метки внутри проверочного окна; только замер потолка",
            script="scratch/geo/exp_oracle.py", source=f"{src} [{key}/{fold}]",
            note=("база — все ключи с учителем; " if per_key else "") + "деревья — пик кривой; замер без меток внутри окна в файле не сохранился")

# ======================================================================== СТРОГАЯ ПОСТАНОВКА
hg = j(OUT / "harness_g2.json")
hsrc = rel(OUT / "harness_g2.json")
BASE = {f: hg["база"][f]["auc"]["300"] for f in ("V8", "E16", "V")}


def harness_row(key, group, hyp, var, dec, script, folds=None, note="", base=None, rules=OKD, source=None, data=hg, srcp=hsrc,
                model="XGBoost"):
    for f, r in data[key].items():
        if folds and f not in folds:
            continue
        bb = BASE[f] if base is None else (base.get(f, "") if isinstance(base, dict) else base)
        add(epoch=STRICT, group=group, hypothesis=hyp, variant=var, model=model, seeds=len(r["by_seed_300"]), seed_agg=MEAN,
            trees=300, window=f, train_rows=r["n_train"], n_cols=r["cols"], auc=r["auc"]["300"], base_auc=bb, decision=dec,
            rules=rules, script=script, source=f"{srcp} [{key}/{f}]", note=note)


# 8. Стенд: база
harness_row("база", "Стенд: база", "Точка отсчёта строгой постановки: 198 колонок, 3 обучающих блока train с отставанием меток 16–24 ч",
            "база стенда", "база", "scratch/geo/harness.py", base={})

# 9. Сдвиг признаков (exp_drift): классификатор train против окна
DR = [("drift_before.json", "test", "TEST", "база стенда"), ("drift_before.json", "V8", "V8", "база стенда"),
      ("drift_after.json", "test", "TEST", "база без дрейфующих колонок + версии в окне фиксированной длины (feats6)"),
      ("drift_after.json", "V8", "V8", "база без дрейфующих колонок + версии в окне фиксированной длины (feats6)")]
for fn, key, win, var in DR:
    d = j(OUT / fn)
    add(epoch=STRICT, group="Сдвиг признаков", hypothesis="Обучающие строки отличимы от строк test и V8 по признакам; накопленные счётчики растут с длиной истории",
        variant=var, model="XGBoost-классификатор", seeds=1, seed_agg=ONE, window=win, train_rows=540901, n_cols=d["cols"],
        metric=ADV, auc=d[key]["adv_auc"], decision="справочно", rules="да: метки клика не используются",
        script="scratch/geo/exp_drift.py", source=f"{rel(OUT / fn)} [{key}/adv_auc]",
        note="самые важные колонки — в том же файле (top_gain)")
d = j(OUT / "drift_after.json")
add(epoch=STRICT, group="Сдвиг признаков", hypothesis="Обучающие строки отличимы от строк test и V8 по признакам; накопленные счётчики растут с длиной истории",
    variant="то же без hour", model="XGBoost-классификатор", seeds=1, seed_agg=ONE, window="TEST", train_rows=540901,
    metric=ADV, auc=d["test"]["adv_auc_no_hour"], decision="справочно", rules="да: метки клика не используются",
    script="scratch/geo/exp_drift.py", source=f"{rel(OUT / 'drift_after.json')} [test/adv_auc_no_hour]")
d = j(OUT / "drift_fp.json")
for key, win, var in (("before_test", "TEST", "база без hour, sub_*, brand_*"), ("before_V8", "V8", "база без hour, sub_*, brand_*"),
                      ("after_test", "TEST", "после feats6, без hour, sub_*, brand_*"), ("after_V8", "V8", "после feats6, без hour, sub_*, brand_*")):
    add(epoch=STRICT, group="Сдвиг признаков", hypothesis="Обучающие строки отличимы от строк test и V8 по признакам; накопленные счётчики растут с длиной истории",
        variant=var, model="XGBoost-классификатор", seeds=1, seed_agg=ONE, window=win, train_rows=540901, n_cols=d[key]["cols"],
        metric=ADV, auc=d[key]["adv_auc"], decision="справочно", rules="да: метки клика не используются",
        script="scratch/geo/exp_drift.py", source=f"{rel(OUT / 'drift_fp.json')} [{key}/adv_auc]",
        note="без колонок, по которым узнаётся блок; главные колонки — ui_ctr, ub_ctr до и g_pop_share после")

# 10. Объявление: прогноз доли кликов по содержимому (feats8) и кластеры (feats5)
HYP_C = "Векторы текста и фото, сжатые моделью уровня объявления в прогноз его доли кликов, помогают там, где своих меток мало"
harness_row("+доля кликов объявления по содержимому", "Признаки объявления", HYP_C,
            "+ прогноз доли кликов объявления по 64 главным компонентам векторов и атрибутам", "взяли", "scratch/geo/feats8.py")
harness_row("+объявление: содержимое и показатели", "Признаки объявления", HYP_C,
            "то же + показатели объявления без меток", "не взяли", "scratch/geo/feats8.py")
harness_row("+объявление: оба варианта", "Признаки объявления", HYP_C,
            "оба прогноза вместе (простой и с показателями)", "не взяли", "scratch/geo/feats8.py")
harness_row("+объявление: полные векторы", "Признаки объявления", HYP_C,
            "то же на полных векторах (896 чисел) вместо 64 главных компонент", "не взяли", "scratch/geo/feats8.py")
harness_row("+объявление: компоненты и полные векторы", "Признаки объявления", HYP_C,
            "оба прогноза: по главным компонентам и по полным векторам", "не взяли", "scratch/geo/feats8.py",
            note="к простому варианту +0,0002 на V8 и E16, ниже порога")
harness_row("+кластеры", "Признаки объявления", "Кластеры объявлений по векторам как ключи: доля кликов «таких же товаров» и интерес устройства к ним",
            "+ кластеры объявлений (k-means по векторам) как ключи", "не взяли", "scratch/geo/feats5.py")

# 11. Устройство (feats9)
harness_row("+доля кликов устройства по профилю", "Признаки устройства",
            "Модель уровня устройства по профилю без меток предскажет его долю кликов",
            "+ прогноз доли кликов устройства по профилю без меток", "не взяли", "scratch/geo/feats9.py")

# 12. Суррогаты (proxy)
HYP_P = "Модель, обученная на следах клика без меток (показ повторят, размер запроса), восполнит метки зоны без меток"
harness_row("+суррогат (обучен на train)", "Суррогаты клика и запроса", HYP_P, "+ модель «показ повторят», обучена на train",
            "не взяли", "scratch/geo/proxy.py")
harness_row("+суррогат (вся лента до блока)", "Суррогаты клика и запроса", HYP_P, "+ та же модель, обучена на всей ленте до блока",
            "не взяли", "scratch/geo/proxy.py", note="на V совпадает с вариантом «обучена на train»: лента до начала val — это train")
harness_row("+прогноз размера запроса (train)", "Суррогаты клика и запроса", HYP_P,
            "+ прогноз размера своего запроса и продолжения сессии по прошлому, обучен на train", "не взяли", "scratch/geo/proxy.py")
harness_row("+прогноз размера запроса (лента)", "Суррогаты клика и запроса", HYP_P,
            "то же, обучен на всей ленте до блока", "не взяли", "scratch/geo/proxy.py",
            note="на V совпадает с вариантом «обучен на train»")

# 13. Учитель в зоне без меток (teacher2)
HYP_T = "Учитель, обученный только на метках до границы, восстановит клики в зоне без меток (16–24 ч перед блоком)"
harness_row("+учитель W=5", "Учитель в зоне без меток", HYP_T, "+ учитель по продолжению 5 минут", "не взяли", "scratch/geo/teacher2.py")
harness_row("+сырой флаг в зоне", "Учитель в зоне без меток", HYP_T, "+ сырые следы клика в зоне без меток", "не взяли", "scratch/geo/teacher2.py")
harness_row("+оба (флаг и W=5)", "Учитель в зоне без меток", HYP_T, "+ учитель и сырые следы вместе", "не взяли", "scratch/geo/teacher2.py")

# 14. Уточнённые доли кликов (feats7)
HYP_7 = "Уточнённые доли кликов по прошлым меткам (иерархия, первые показы, час суток, затухание) добавят сигнал"
harness_row("f7 g1+g2+g3+g4+g5+g6+g7 @V8,E16,V", "Уточнённые доли кликов", HYP_7, "+ все семь групп, 39 колонок", "не взяли",
            "scratch/geo/feats7.py")
F7 = {"g1": "сглаживание к категории, подкатегории, бренду", "g2": "только первые показы пары", "g3": "прошлые запросы из одной и нескольких строк",
      "g4": "те же часы суток накануне", "g5": "устройство по сессиям и ценовым корзинам", "g6": "псевдо-продавец и бренд × цена",
      "g7": "затухание по возрасту метки"}
for gk in ("g2", "g3", "g4", "g5", "g6", "g7"):
    harness_row(f"f7 {gk} @V8", "Уточнённые доли кликов", HYP_7, f"+ группа {gk}: {F7[gk]}", "не взяли", "scratch/geo/feats7.py")
harness_row("f7 g1 @E16", "Уточнённые доли кликов", HYP_7, f"+ группа g1: {F7['g1']}", "не взяли", "scratch/geo/feats7.py")
m = re.search(r"f7 g1\s+V8\s+колонок (\d+)\s+AUC@200/300/400 = ([\d.]+) / ([\d.]+) / ([\d.]+)\s+по сидам@300 \[([\d., ]+)\]",
              (OUT / "exp_labels2_try1.log").read_text())
add(epoch=STRICT, group="Уточнённые доли кликов", hypothesis=HYP_7, variant=f"+ группа g1: {F7['g1']}", model="XGBoost", seeds=2,
    seed_agg=MEAN, trees=300, window="V8", train_rows=540901, n_cols=int(m.group(1)), auc=float(m.group(3)), base_auc=BASE["V8"],
    decision="не взяли", rules=OKD, script="scratch/geo/feats7.py", source=f"{rel(OUT / 'exp_labels2_try1.log')} [f7 g1 V8]",
    note="первая попытка прогона; в harness_g2.json этот замер не записан")

# 15. Накопленные счётчики (feats6)
f6 = j(OUT / "feats6.json")
F6 = {"add": ("+ версии счётчиков в окне фиксированной длины (82 колонки)", "не взяли"),
      "repl": ("65 дрейфующих счётчиков заменены версиями в окне", "не взяли"),
      "drop": ("− 65 накопленных счётчиков", "не взяли"),
      "ctr": ("− 14 долей кликов с априорной заглушкой при n = 0", "не взяли")}
for key, (var, dec) in F6.items():
    for f, r in f6[key].items():
        add(epoch=STRICT, group="Накопленные счётчики", hypothesis="Суммы «с начала данных» в test больше, чем видела модель; версии в окне фиксированной длины уберут сдвиг",
            variant=var, model="XGBoost", seeds=2, seed_agg=MEAN, trees=300, window=f, n_cols=r["cols"], auc=r["auc300"],
            base_auc=BASE[f], decision=dec, rules=OKD, script="scratch/geo/feats6.py", source=f"{rel(OUT / 'feats6.json')} [{key}/{f}]",
            note="на V8 +0,0004, на E16 0, на V −0,0002: нейтрально" if key == "drop" else "")

# 16. Состав обучающих строк (exp_trainset)
HYP_S = "Ранние строки train (без меток или с малым числом меток) как дополнительные обучающие"
harness_row("G16 + ранние без меток", "Состав обучающих строк", HYP_S, "+ два ранних блока train без меток (граница 0)", "не взяли",
            "scratch/geo/exp_trainset.py")
harness_row("G16 + ранние, метки до 480", "Состав обучающих строк", HYP_S, "+ два ранних блока train с метками до 08:00 19.10", "не взяли",
            "scratch/geo/exp_trainset.py", note="на E16 +0,0006, на V8 −0,0005")

# 17. Дистилляция (distill), XGBoost на процессоре, 2 сида, 300 деревьев
ds = j(OUT / "distill_on_cpu.json")
dsrc = rel(OUT / "distill_on_cpu.json")
for part, folds in (("V8+V", ("V8", "V")), ("E16", ("E16",))):
    for f in folds:
        st = ds[part]["student"][f]
        b = (st["0.0"]["0"]["300"] + st["0.0"]["1"]["300"]) / 2
        for lam in ("0.0", "0.3", "0.5", "0.7", "1.0"):
            a = (st[lam]["0"]["300"] + st[lam]["1"]["300"]) / 2
            add(epoch=STRICT, group="Дистилляция", hypothesis="Ученик на строгих признаках перенимает знание учителя, видевшего свежие метки обучающих строк",
                variant="доля мягкой цели 0 (база на процессоре)" if lam == "0.0" else f"доля мягкой цели {lam.replace('.', ',')}",
                model="XGBoost (CPU)", seeds=2, seed_agg=MEAN, trees=300, window=f, train_rows=ds[part]["n_train"], auc=a,
                base_auc="" if lam == "0.0" else b, decision="база" if lam == "0.0" else "не взяли",
                rules="да: учитель видит метки только обучающих строк train, на проверочных строках не применяется",
                script="scratch/geo/distill.py", source=f"{dsrc} [{part}/student/{f}/{lam}/сиды 0,1/300]",
                note=f"AUC учителя вне фолда {ds[part]['teacher_oof_auc']:.4f}".replace(".", ","))

# 18. Настройки XGBoost (exp_tune)
tu = j(OUT / "tune.json")
tsrc = rel(OUT / "tune.json")
for c, r in tu["xgb_search"].items():
    for f in ("V8", "E16"):
        add(epoch=STRICT, group="Настройки XGBoost", hypothesis="Другие настройки XGBoost дадут прирост на той же таблице",
            variant=f"конфигурация {c} (случайный поиск)", model="XGBoost", seeds=1, seed_agg=ONE, trees=r["rounds"], window=f,
            auc=r[f], decision="не взяли", rules=OKD, script="scratch/geo/exp_tune.py", source=f"{tsrc} [xgb_search/{c}/{f}]",
            note="параметры — в том же файле; один сид, сравнивать между собой")
for c, r in tu["xgb_confirm"].items():
    for f in ("V8", "E16", "V"):
        if f in r:
            add(epoch=STRICT, group="Настройки XGBoost", hypothesis="Другие настройки XGBoost дадут прирост на той же таблице",
                variant=f"конфигурация {c}, проверка на 2 сидах", model="XGBoost", seeds=2, seed_agg=MEAN, trees=r["rounds"],
                window=f, auc=r[f]["mean"], base_auc=BASE[f], decision="не взяли", rules=OKD, script="scratch/geo/exp_tune.py",
                source=f"{tsrc} [xgb_confirm/{c}/{f}]", note="база — стенд с настройками по умолчанию, 300 деревьев")
w = tu["weights"]
r = w["последний блок x2/V8"]
add(epoch=STRICT, group="Настройки XGBoost", hypothesis="Двойной вес строк последнего блока приблизит модель к test",
    variant="конфигурация c02, вес последнего блока ×2", model="XGBoost", seeds=2, seed_agg=MEAN, trees=w["rounds"], window="V8",
    auc=r["mean"], base_auc=r["no_weight"]["mean"], decision="не взяли", rules=OKD, script="scratch/geo/exp_tune.py",
    source=f"{tsrc} [weights/последний блок x2/V8]", note="база — c02 без весов")
r = w["последний блок x2/E16"]
add(epoch=STRICT, group="Настройки XGBoost", hypothesis="Двойной вес строк последнего блока приблизит модель к test",
    variant="конфигурация c02, вес последнего блока ×2", model="XGBoost", seeds=2, seed_agg=MEAN, trees=w["rounds"], window="E16",
    auc=r["mean"], decision="не взяли", rules=OKD, script="scratch/geo/exp_tune.py",
    source=f"{tsrc} [weights/последний блок x2/E16]", note="c02 без весов на E16 на 2 сидах не мерили")

# 19. Настройки нейросети (exp_tune nn)
nn = tu["nn"]
NNV = {"d4": "итоговая: ширина 256, 2 слоя, 2 cross-слоя ранга 16, dropout 0,1, шаг 0,002, 4 эпохи",
       "a4 (без cross)": "без cross-слоёв", "d4 w128": "ширина 128", "d4 w384": "ширина 384", "d2": "2 эпохи", "d3": "3 эпохи",
       "d5": "5 эпох", "d6": "6 эпох", "d4 drop0.2": "dropout 0,2", "d4 drop0.3": "dropout 0,3", "d4 lr0.001": "шаг 0,001",
       "d4 lr0.003": "шаг 0,003"}
for f in ("V8", "V"):
    b = nn[f"d4/{f}"]["seeds_avg"]
    for k, var in NNV.items():
        r = nn[f"{k}/{f}"]
        add(epoch=STRICT, group="Настройки нейросети", hypothesis="Ширина, cross-слои, число эпох, dropout и шаг меняют AUC сети",
            variant=var, model="Нейросеть (MLP + cross)", seeds=len(r["by_seed"]), seed_agg=AVG, trees=epochs_word(r['cfg']['epochs']),
            window=f, auc=r["seeds_avg"], base_auc="" if k == "d4" else b, decision="взяли" if k == "d4" else "не взяли",
            rules=OKD, script="scratch/geo/exp_tune.py", source=f"{tsrc} [nn/{k}/{f}/seeds_avg]",
            note="среднее AUC отдельных сидов — one_seed_mean в том же файле")

# 20. Нейросеть с вниманием (nn_seq)
sq = j(OUT / "nn_seq.json")
ssrc = rel(OUT / "nn_seq.json")
SQ = {"база": ("сеть на таблице стенда", 4), "+hist": ("+ внимание к выданной истории", 3),
      "+feed": ("+ внимание к прошлым показам в ленте", 3), "+both": ("+ внимание к истории и к ленте", 3)}
for f in ("V8", "E16", "V"):
    b = sq["stage2"][f"база/{f}"]["auc_mean_pred"]
    for k, (var, ep) in SQ.items():
        r = sq["stage2"][f"{k}/{f}"]
        add(epoch=STRICT, group="Нейросеть с вниманием к последовательностям",
            hypothesis="Внимание к выданной истории и к прошлым показам даст сигнал об устройстве, которого нет в счётчиках",
            variant=var, model="Нейросеть (MLP + cross)", seeds=len(r["auc_by_seed"]), seed_agg=AVG, trees=epochs_word(r['epochs']),
            window=f, auc=r["auc_mean_pred"], base_auc="" if k == "база" else b, decision="база" if k == "база" else "не взяли",
            rules=OKD, script="scratch/geo/nn_seq.py", source=f"{ssrc} [stage2/{k}/{f}]",
            note="" if k == "база" else "эпохи выбраны на E16 и V (этап 1); база — 4 эпохи, контроль базы на 3 эпохах — отдельной строкой")
    r = sq["ctrl"][f"база e3/{f}"]
    add(epoch=STRICT, group="Нейросеть с вниманием к последовательностям",
        hypothesis="Внимание к выданной истории и к прошлым показам даст сигнал об устройстве, которого нет в счётчиках",
        variant="контроль: сеть на таблице стенда, 3 эпохи", model="Нейросеть (MLP + cross)", seeds=len(r["auc_by_seed"]),
        seed_agg=AVG, trees="3 эпохи", window=f, auc=r["auc_mean_pred"], base_auc=b, decision="справочно", rules=OKD,
        script="scratch/geo/nn_seq.py", source=f"{ssrc} [ctrl/база e3/{f}]")

# 21–22. Ноутбук analysis/mlp.ipynb
mj = j(ROOT / "results/mlp_experiments.json")
msrc = "results/mlp_experiments.json"
e1 = mj["exp1_base"]
M1 = {"logreg": ("Логистическая регрессия", "логистическая регрессия: signed log1p, one-hot 50 частых значений", "не взяли"),
      "nn": ("Нейросеть (src/models/nn.py)", "нейросеть: 3 канала на число, эмбеддинги, 2 cross-слоя, 4 эпохи", "справочно"),
      "xgb": ("XGBoost", "XGBoost: глубина 7, шаг 0,03, 500 деревьев", "база"),
      "mix": ("Смесь сети и XGBoost", "среднее рангов сети и XGBoost, пары сидов", "взяли")}
for f in ("V8", "V"):
    b = sum(e1["xgb"][f]["auc"]) / len(e1["xgb"][f]["auc"])
    for k, (model, var, dec) in M1.items():
        a = e1[k][f]["auc"]
        add(epoch=STRICT, group="Ноутбук: модели на одной таблице", hypothesis="Какая модель лучше на одной таблице стенда и даёт ли смесь сети и деревьев прирост",
            variant=var, model=model, seeds=len(a), seed_agg=MEAN, trees="500" if k == "xgb" else ("4 эпохи" if k == "nn" else ""),
            window=f, train_rows=e1["n_train"], n_cols=e1["cols"], auc=sum(a) / len(a), base_auc="" if k == "xgb" else b,
            decision=dec, rules="да: преобразования оцениваются только по train", script="analysis/mlp.ipynb",
            source=f"{msrc} [exp1_base/{k}/{f}/auc]", note=f"AUC среднего прогноза сидов {e1[k][f]['auc_seed_avg']:.5f}".replace(".", ","))
M2 = {"exp2_б": ("+ 32 главные компоненты векторов текста и фото напрямую", "не взяли"),
      "exp2_в": ("+ прогноз доли кликов объявления по векторам (content_feats)", "взяли"),
      "exp2_г": ("− 8 колонок близости к истории по векторам (h_txt_*, h_img_*)", "не взяли")}
for f in ("V8", "V"):
    for model, mname, k in (("nn", "Нейросеть (src/models/nn.py)", 3), ("xgb", "XGBoost", 2), ("mix", "Смесь сети и XGBoost", 2)):
        b = sum(e1[model][f]["auc"][:k]) / k
        for key, (var, dec) in M2.items():
            r = mj[key]
            a = r[model][f]["auc"][:k]
            add(epoch=STRICT, group="Ноутбук: векторы текста и фото", hypothesis="Векторы текста и фото помогают только в сжатом виде — как априорная доля кликов объявления",
                variant=var, model=mname, seeds=k, seed_agg=MEAN, window=f, train_rows=r["n_train"], n_cols=r["cols"],
                auc=sum(a) / k, base_auc=b, decision=dec, rules="да: преобразования оцениваются только по train",
                script="analysis/mlp.ipynb", source=f"{msrc} [{key}/{model}/{f}/auc[:{k}]]",
                note=f"база — та же модель на таблице без добавок, сиды 0–{k - 1} ({msrc} exp1_base)")

# 23. Итоговые модели s3 (база, 198 колонок) и s4 (204 колонки)
fin = {}
for tag in ("s3", "s4"):
    d = j(OUT / f"final_{tag}.json")
    x = j(OUT / f"gbm_{tag}_xgb.json")
    fin[tag] = {"lgb": d, "xgb": x}
cat = {}
for line in (OUT / "cat_s4.log").read_text().splitlines():
    m = re.search(r"cat (V8|V) среднее сидов AUC ([\d.]+)", line)
    if m:
        cat[m.group(1)] = float(m.group(2))
TAGV = {"s3": ("итог без прогноза доли кликов объявления, 198 колонок", "справочно", 198),
        "s4": ("итог: база + прогноз доли кликов объявления, 204 колонки", "взяли", 204)}
for tag in ("s3", "s4"):
    var, dec, nc = TAGV[tag]
    for f in ("V8", "V"):
        add(epoch=STRICT, group="Итоговые модели", hypothesis="Четыре семейства моделей на одной итоговой таблице; прирост от прогноза доли кликов объявления сохраняется у полных моделей",
            variant=var, model="LightGBM", seeds=3, seed_agg=AVG, trees=600, window=f, train_rows=540901, n_cols=nc,
            auc=fin[tag]["lgb"][f"lgb/{f}"], base_auc=fin["s3"]["lgb"][f"lgb/{f}"] if tag == "s4" else "", decision=dec, rules=OKD,
            script="scratch/geo/final.py", source=f"{rel(OUT / f'final_{tag}.json')} [lgb/{f}]",
            note="база — та же модель на s3" if tag == "s4" else "")
        add(epoch=STRICT, group="Итоговые модели", hypothesis="Четыре семейства моделей на одной итоговой таблице; прирост от прогноза доли кликов объявления сохраняется у полных моделей",
            variant=var, model="XGBoost", seeds=3, seed_agg=AVG, trees=500, window=f, train_rows=540901, n_cols=nc,
            auc=fin[tag]["xgb"][f], base_auc=fin["s3"]["xgb"][f] if tag == "s4" else "", decision=dec, rules=OKD,
            script="scratch/geo/gbm_gpu.py", source=f"{rel(OUT / f'gbm_{tag}_xgb.json')} [{f}]",
            note=("база — та же модель на s3" if tag == "s4" else "совпадает с XGBoost в ноутбуке mlp.ipynb (AUC среднего прогноза 3 сидов)"))
    if tag == "s4":
        for f in ("V8", "V"):
            add(epoch=STRICT, group="Итоговые модели", hypothesis="Четыре семейства моделей на одной итоговой таблице; прирост от прогноза доли кликов объявления сохраняется у полных моделей",
                variant=var, model="CatBoost (родные категории, CPU)", seeds=2, seed_agg=AVG, trees=600, window=f, train_rows=540901,
                n_cols=nc, auc=cat[f], decision=dec, rules=OKD, script="scratch/geo/cat_cpu.py",
                source=f"{rel(OUT / 'cat_s4.log')} [cat {f} среднее сидов AUC]", note="на s3 CatBoost не запускали")

# 24. Весь train и признаки команды (exp_union), стенд XGBoost
hf = j(OUTF / "harness_g2.json")
fsrc = rel(OUTF / "harness_g2.json")
UBASE = {f: hf["наши, как в итоге"][f]["auc"]["300"] for f in ("V8", "V")}
FBASE = {f: hf["весь train: наши"][f]["auc"]["300"] for f in ("V8", "V")}
HYP_U = "Признаки команды, разрешённые правилами, и весь train со свежими метками добавляют сигнал к нашим признакам"
RU = "да: входы команды без строк той же минуты; метки только train"
U = [("наши, как в итоге", "наши признаки, 3 блока train (как в итоге s4)", "база", {}),
     ("наши + их без меток", "+ 109 входов команды без меток", "справочно", UBASE),
     ("наши + все их", "+ все 141 вход команды (32 по меткам — только на V)", "справочно", UBASE),
     ("весь train: наши", "наши признаки, весь train после первых 8 часов, метки свежие (0–8 ч)", "справочно", UBASE),
     ("весь train: наши + их без меток", "весь train + 109 входов команды без меток", "справочно", FBASE),
     ("весь train: наши + все их", "весь train + все 141 вход команды (только V)", "справочно", FBASE),
     ("весь train: наши + их б/м, без t_from_b0", "весь train + входы без меток, без признака отставания меток", "справочно", FBASE)]
UNOTE = {"наши + их без меток": "база — наши признаки на 3 блоках",
         "наши + все их": "база — наши признаки на 3 блоках; на V8 не мерили: метки у этих входов свежее, чем будут у test",
         "весь train: наши": "база — наши признаки на 3 блоках",
         "весь train: наши + их без меток": "база — весь train, только наши признаки; этот состав пошёл в s6",
         "весь train: наши + все их": "база — весь train, только наши признаки; только V",
         "весь train: наши + их б/м, без t_from_b0": "база — весь train, только наши признаки"}
for key, var, dec, base in U:
    note = UNOTE.get(key, "")
    harness_row(key, "Весь train и признаки команды", HYP_U, var, dec, "scratch/geo/exp_union.py", base=base, rules=RU,
                data=hf, srcp=fsrc, note=note)

# 25. Итоговые модели на всём train (s6)
l6 = j(OUTF / "final_s6.json")
x6 = j(OUTF / "gbm_s6_xgb.json")
nn6, cat6, bl6 = {}, {}, {}
for line in (OUTF / "nn_s6.log").read_text().splitlines():
    m = re.search(r"(V8|V) AUC среднего 8 сидов ([\d.]+)", line)
    if m:
        nn6[m.group(1)] = float(m.group(2))
for line in (OUTF / "cat_s6.log").read_text().splitlines():
    m = re.search(r"cat (V8|V) среднее сидов AUC ([\d.]+)", line)
    if m:
        cat6[m.group(1)] = float(m.group(2))
fold = None
for line in (OUTF / "blend_s6.log").read_text().splitlines():
    m = re.match(r"--- (V8|V):", line)
    if m:
        fold = m.group(1)
    m = re.search(r"среднее рангов\s+AUC ([\d.]+)", line)
    if m:
        bl6[fold] = float(m.group(1))
HYP_6 = "Четыре модели на всём train с признаками команды без меток лучше итога s4"
S6V = "весь train + входы команды без меток, 313 колонок"
for f in ("V8", "V"):
    add(epoch=STRICT, group="Итоговые модели на всём train", hypothesis=HYP_6, variant=S6V, model="LightGBM", seeds=3, seed_agg=AVG,
        trees=600, window=f, train_rows=995748, n_cols=313, auc=l6[f"lgb/{f}"], base_auc=fin["s4"]["lgb"][f"lgb/{f}"],
        decision="справочно", rules=RU, script="scratch/geo/final.py", source=f"{rel(OUTF / 'final_s6.json')} [lgb/{f}]",
        note="база — LightGBM s4")
    add(epoch=STRICT, group="Итоговые модели на всём train", hypothesis=HYP_6, variant=S6V, model="XGBoost", seeds=3, seed_agg=AVG,
        trees=500, window=f, train_rows=995748, n_cols=313, auc=x6[f], base_auc=fin["s4"]["xgb"][f], decision="справочно", rules=RU,
        script="scratch/geo/gbm_gpu.py", source=f"{rel(OUTF / 'gbm_s6_xgb.json')} [{f}]", note="база — XGBoost s4")
    add(epoch=STRICT, group="Итоговые модели на всём train", hypothesis=HYP_6, variant=S6V, model="Нейросеть (MLP + cross)", seeds=8,
        seed_agg=AVG, trees="4 эпохи", window=f, train_rows=995748, n_cols=313, auc=nn6[f], decision="справочно", rules=RU,
        script="scratch/geo/nn.py", source=f"{rel(OUTF / 'nn_s6.log')} [{f} AUC среднего 8 сидов]",
        note="у сети s4 нет файла с AUC, база не указана")
    add(epoch=STRICT, group="Итоговые модели на всём train", hypothesis=HYP_6, variant=S6V, model="CatBoost (родные категории, CPU)",
        seeds=2, seed_agg=AVG, trees=600, window=f, train_rows=995748, n_cols=313, auc=cat6[f], base_auc=cat[f], decision="справочно",
        rules=RU, script="scratch/geo/cat_cpu.py", source=f"{rel(OUTF / 'cat_s6.log')} [cat {f} среднее сидов AUC]",
        note="база — CatBoost s4")
    add(epoch=STRICT, group="Итоговые модели на всём train", hypothesis=HYP_6, variant=S6V, model="Среднее рангов четырёх моделей",
        seeds="", seed_agg="", window=f, train_rows=995748, n_cols=313, auc=bl6[f], decision="справочно", rules=RU,
        script="scratch/geo/blend.py", source=f"{rel(OUTF / 'blend_s6.log')} [{f} среднее рангов]",
        note="файл прогноза scratch/geo/out_full/submission_full.csv; у смеси s4 нет файла с AUC, база не указана")

# 26. Сравнение с моделями команды (strict_compare)
rows_auc = list(csv.DictReader((TEAM / "auc.csv").open()))
dci = {(r["model"], r["fold"]): r for r in csv.DictReader((TEAM / "delta_ci.csv").open())}
runs = {(r["case"], r["fold"]): r for r in csv.DictReader((TEAM / "runs.csv").open())}   # только fusion_cat_wide
TM ={"fusion_cat_wide": ("CatBoost широкий (fusion_cat_wide)", "fusion_cat_wide", 2, 295),
      "neural_semantic_aux": ("Нейросеть команды (neural_semantic_aux)", "neural_semantic_aux", 2, ""),
      "pair_cat_wide+neural_50_50": ("Смесь 50/50 CatBoost и нейросети команды", "pair_cat_neural", 4, "")}
combined = {}
for r in rows_auc:
    if "+" in r["seed"]:
        combined[(r["model"], r["variant"], r["fold"])] = r
for model, (mname, dkey, ns, trees) in TM.items():
    for f in ("T3", "V"):
        c = combined[(model, "control", f)]
        s = combined[(model, "strict", f)]
        fus = model == "fusion_cat_wide"
        rc, rs = runs[("control", f)], runs[("strict", f)]
        add(epoch=STRICT, group="Сравнение с моделями команды", hypothesis="Сколько теряют модели команды, если убрать входы, запрещённые правилами 07.12",
            variant="контроль: все входы, включая запрещённые", model=mname, seeds=ns, seed_agg=AVG, trees=trees, window=f,
            train_rows=rc["fit_rows"] if fus else "", n_cols=rc["columns"] if fus else "", auc=c["auc"], decision="справочно",
            rules="нет: 48 входов из строк той же минуты (размер запроса, соседи по запросу)",
            script=f"{TEAM_REL}/fusion_strict.py", source=f"{TEAM_REL}/auc.csv [{model}/control/{f}/seed {c['seed']}]",
            note="окно T3 — те же строки, что E16 (вечер 20.10), геометрия обучения команды" if f == "T3" else "")
        dd = dci[(dkey, f)]
        add(epoch=STRICT, group="Сравнение с моделями команды", hypothesis="Сколько теряют модели команды, если убрать входы, запрещённые правилами 07.12",
            variant="строго: 48 запрещённых входов убраны (174 из 222)" if fus else "строго: запрещённые входы убраны", model=mname, seeds=ns, seed_agg=AVG, trees=trees, window=f,
            train_rows=rs["fit_rows"] if fus else "", n_cols=rs["columns"] if fus else "", auc=s["auc"], base_auc=c["auc"], decision="справочно",
            rules=f"да: разбор входов в {TEAM_REL}/inputs_strict.csv",
            script=f"{TEAM_REL}/fusion_strict.py", source=f"{TEAM_REL}/auc.csv [{model}/strict/{f}/seed {s['seed']}]",
            note=(f"разница строго − контроль {float(dd['strict_minus_control']):.4f}, 95% интервал "
                  f"[{float(dd['ci95_low']):.4f}; {float(dd['ci95_high']):.4f}] ({TEAM_REL}/delta_ci.csv)").replace(".", ","))

# 27. Ночь 08.12: проверки поверх варианта «весь train + входы команды без меток» (стенд, GEO_GEOM=g2f)
import ast
hn = j(OUTF / "harness_g2f.json")
nsrc = rel(OUTF / "harness_g2f.json")
RN = "да: обучающие блоки со свежими метками; признаки проверочных строк по правилам (в стенде scratch/geo у обучающих строк конец сессии считался по всей ленте, исправлено в src/strict)"
TB = {f: hn["башни: контроль"][f]["auc"]["300"] for f in ("V8", "V")}
HYP_T = "Гипотеза Дениса: произведение двух башен (устройство и объявление), обученных на клик, как признак бустинга"
for key, var in [("башни: контроль", "контроль: наши признаки + 109 входов команды, весь train"),
                 ("башни: + произведение, без id", "+ произведение башен, башни без id"),
                 ("башни: + 6 колонок, без id", "+ 6 колонок (произведение, логит, смещения, нормы), без id"),
                 ("башни: + произведение, с id", "+ произведение башен, с эмбеддингами id"),
                 ("башни: + 6 колонок, с id", "+ 6 колонок, с эмбеддингами id"),
                 ("башни: + 6 колонок, цель повтор", "+ 6 колонок, цель «пару показали снова через 1–4 минуты»")]:
    harness_row(key, "Две башни (гипотеза Дениса)", HYP_T, var, "база" if key.endswith("контроль") else "не взяли",
                "scratch/geo/feats10.py", base={} if key.endswith("контроль") else TB, rules=RN, data=hn, srcp=nsrc,
                note="сеть для блока учится только на метках до его границы; проверка порчей меток пройдена (out_full/tower.log)")
CB = {f: hn["сборка: база s6, до 800 деревьев"][f]["auc"]["500"] for f in ("V8", "V")}
HYP_C = "Малые плюсы складываются: длинное обучение и признак объявления на полных векторах поверх лучшего варианта"
for key, var in [("сборка: база s6, до 800 деревьев", "контроль, кривая до 800 деревьев"),
                 ("сборка: + полные векторы", "+ прогноз доли кликов объявления на полных векторах (896 чисел)")]:
    for f, r in hn[key].items():
        pk, kk = peak(r["auc"])
        add(epoch=STRICT, group="Сборка из лучшего", hypothesis=HYP_C, variant=var, model="XGBoost", seeds=2, seed_agg=MEAN, trees=500,
            window=f, train_rows=r["n_train"], n_cols=r["cols"], auc=r["auc"]["500"], base_auc="" if "контроль" in var else CB[f],
            decision="база" if "контроль" in var else "не взяли", rules=RN, script="scratch/geo/exp_combo.py",
            source=f"{nsrc} [{key}/{f}]", note=f"максимум кривой {pk:.5f} на {kk} деревьях".replace(".", ","))
HYP_I = "Настройки под вдвое больший train: веса строк, глубина, шаг, смешанные отставания меток"
imp, IB = [], {}
for line in (OUTF / "exp_improve.log").read_text().splitlines():
    m = re.search(r"\] (.+?)\s+(V8|V)\s+строк\s+(\d+)\s+(\{.*\})\s*$", line)
    if m:
        imp.append((m.group(1).strip(), m.group(2), int(m.group(3)), ast.literal_eval(m.group(4))))
for name, f, n_tr, curve in imp:
    if name.startswith("контроль"):
        IB[f] = curve[500]
for name, f, n_tr, curve in imp:
    ctrl = name.startswith("контроль")
    pk, kk = max(((v, k) for k, v in curve.items()))
    add(epoch=STRICT, group="Настройки на всём train", hypothesis=HYP_I, variant=name, model="XGBoost", seeds=2, seed_agg=MEAN, trees=500,
        window=f, train_rows=n_tr, auc=curve[500], base_auc="" if ctrl else IB[f], decision="база" if ctrl else "не взяли", rules=RN,
        script="scratch/geo/exp_improve.py", source=f"{rel(OUTF / 'exp_improve.log')} [{name} {f}]",
        note=f"максимум кривой {pk:.5f} на {kk} деревьях".replace(".", ","))
ns = j(OUTF / "nn_s6_search.json")
NNAME = {"d3": "3 эпохи", "d4": "как в итоге: 4 эпохи, ширина 256, cross ранга 16", "d5": "5 эпох", "d6": "6 эпох", "k4": "cross ранга 32",
         "k6": "cross ранга 32, 6 эпох", "dw4": "ширина 512", "dw6": "ширина 512, 6 эпох", "de4": "эмбеддинги категорий 10",
         "dd4": "три слоя MLP"}
for key, r in ns.items():
    v, f, _ = key.split("/")
    add(epoch=STRICT, group="Настройки сети на всём train", hypothesis="Сети на вдвое большем train нужна другая ёмкость или длина обучения",
        variant=NNAME.get(v, v), model="Нейросеть (MLP + cross)", seeds=1, seed_agg=ONE, window=f, auc=r["curve"][-1],
        base_auc="" if v == "d4" else ns[f"d4/{f}/s0"]["curve"][-1], decision="база" if v == "d4" else "не взяли", rules=RN,
        script="scratch/geo/nn.py", source=f"{rel(OUTF / 'nn_s6_search.json')} [{key}]",
        note="AUC по эпохам: " + ", ".join(f"{x:.5f}" for x in r["curve"]).replace(".", ",") + "; один сид, разброс между сидами около 0,0005")
tb = j(OUTF / "team_blend.json")
TBASE = tb["наши четыре (s6)"]["V"]
for name, r in tb.items():
    if not isinstance(r, dict):
        continue
    note = ""
    if "ci95" in r:
        note = f"разница к нашей смеси {r['delta_V']:+.5f}, 95% интервал [{r['ci95'][0]:+.5f}; {r['ci95'][1]:+.5f}], бутстреп по устройствам".replace(".", ",")
    add(epoch=STRICT, group="Модели команды в смеси", hypothesis="Модели команды, переобученные по правилам, добавляют разнообразия нашей смеси",
        variant=name, model="смесь по рангам", seed_agg=AVG, window="V", auc=r["V"], base_auc="" if name == "наши четыре (s6)" else TBASE,
        decision="база" if name == "наши четыре (s6)" else ("справочно" if name == "пара команды по правилам" else "не взяли"),
        rules="да: модели команды обучены только на train, входы по меткам у test видят только клики train",
        script="scratch/geo/exp_team_blend.py", source=f"{rel(OUTF / 'team_blend.json')} [{name}]", note=note)
# точка отсчёта Дениса по правилам: замер команды, не наш
den = {r["fold"]: r for r in csv.DictReader((ROOT / "research/evidence/catboost_67/catboost_blends.csv").open())
       if r["method"] == "seed_average" and r["model"] == "without_request_size"}
for f in ("T3", "V"):
    r = den[f]
    add(epoch=STRICT, group="Сравнение с моделями команды", hypothesis="Сколько даёт CatBoost из src/ (67 входов) без размера запроса",
        variant="CatBoost Дениса, 67 входов, без размера запроса (замер команды)", model="CatBoost", seeds=2, seed_agg=AVG, trees=157,
        window=f, n=int(r["rows"]), auc=float(r["auc"]), base_auc=float(r["reference_auc"]), decision="справочно",
        rules="да для val: без размера запроса, метки только train; прогноз для test в их коде видит клики val",
        script="research/reproduce/scripts/payload/analysis/catboost_research.py",
        source=f"research/evidence/catboost_67/catboost_blends.csv [{f}/seed_average/without_request_size]",
        note="база — та же модель с размером запроса; сиды 42 и 91")

# ------------------------------------------------------------------ новый участник смеси: модель другого рода (вечер 08.12)
# Каждая строка — смесь «сеть + LightGBM + участник»: вес участника выбран на первых 8 часах val, AUC на V8.
# Числа пишет scratch/div/member_eval.py в scratch/div/results.csv, база — scratch/div/base.json.
DIV = ROOT / "scratch/div"
if (DIV / "results.csv").exists():
    DH = {
        "seq": "Сеть на сырых векторах объявления, выданной истории и ленты без ручных счётчиков достаёт сигнал, которого нет у деревьев",
        "fm": "Модель только из аддитивных членов и парных взаимодействий по корзинам и id (FM, FwFM, логрегрессия) добавит смеси",
        "local": "Локальные и непараметрические оценки (соседи, аддитивная модель, ядерная регрессия) устроены иначе и добавят смеси",
        "views": "Деревья на части семейств признаков или с другим устройством ансамбля слабо коррелируют с бустингами и добавят смеси",
        "tabdl": "Табличная сеть другого устройства (другие эмбеддинги чисел, внимание между признаками) учит другую функцию",
    }
    DV = {  # имя замера: (направление, вариант, сидов, скрипт)
        "seq_full_s0": ("seq", "сеть на последовательностях: векторы, лента, история, поля строки", 1, "seq/seq.py"),
        "seq_pure_s0": ("seq", "сеть на последовательностях без полей строки", 1, "seq/seq.py"),
        "seq_full_3seeds": ("seq", "сеть на последовательностях: векторы, лента, история, поля строки", 3, "seq/seq.py"),
        "fm_k4_noid_s0": ("fm", "FM ранга 4, все поля в корзинах, без id", 1, "fm/train_fm.py"),
        "fwfm_k4_i_drop_s0": ("fm", "FwFM ранга 4 + id объявления, без счётчиков меток", 1, "fm/train_fm.py"),
        "fwfm_k4_i_drop_5s": ("fm", "FwFM ранга 4 + id объявления, без счётчиков меток", 5, "fm/train_fm.py"),
        "fwfm_k4_noid_drop_5s": ("fm", "FwFM ранга 4 без id, без счётчиков меток", 5, "fm/train_fm.py"),
        "lr_bins_3s": ("fm", "логистическая регрессия на корзинах, все поля", 3, "fm/train_fm.py"),
        "fm_k4_i_drop_lowlr_3s": ("fm", "FM ранга 4 + id объявления, малый шаг, 3 эпохи", 3, "fm/train_fm.py"),
        "local_gam": ("local", "аддитивная модель по корзинам (GAM)", 3, "local/gam.py"),
        "local_knn_emb_s0": ("local", "ближайшие соседи в предпоследнем слое сети, k = 1000", 1, "local/knn.py"),
        "local_knn_emb_3s": ("local", "ближайшие соседи в предпоследнем слое сети, k = 1000", 3, "local/knn.py"),
        "local_knn_h1_s0": ("local", "ближайшие соседи в первом скрытом слое сети", 1, "local/knn.py"),
        "local_knn_lgb40": ("local", "ближайшие соседи по 40 главным признакам LightGBM", 1, "local/knn.py"),
        "local_rff_lgb40": ("local", "ядерная логрегрессия на случайных признаках Фурье по 40 главным признакам", 3, "local/rff.py"),
        "views_va_nolab_s1": ("views", "XGBoost без признаков по меткам (244 колонки)", 1, "views/views.py"),
        "views_vb_lab_s1": ("views", "XGBoost: поля строки, метки, прогноз доли кликов объявления (98 колонок)", 1, "views/views.py"),
        "views_vc_content_s1": ("views", "XGBoost: поля строки, история, граф, содержимое (79 колонок)", 1, "views/views.py"),
        "views_vd_stream_s1": ("views", "XGBoost: поля строки, лента, признаки команды (206 колонок)", 1, "views/views.py"),
        "views_vmix_s1": ("views", "среднее рангов четырёх XGBoost на частях признаков", 1, "views/mix.py"),
        "views_rf_s1": ("views", "случайный лес (XGBoost, 300 деревьев глубины 10)", 1, "views/views.py"),
        "views_lgb_linear_s1": ("views", "LightGBM с линейной моделью в листьях", 1, "views/views.py"),
        "views_lgb_linear_s3": ("views", "LightGBM с линейной моделью в листьях", 3, "views/views.py"),
        "tabdl_ple": ("tabdl", "MLP 3×512 с кусочно-линейными эмбеддингами чисел (PLE)", 3, "tabdl/tabdl.py"),
        "tabdl_ftt": ("tabdl", "FT-Transformer на токенах PLE, 2 слоя", 3, "tabdl/tabdl.py"),
        "tabdl_ple_ftt": ("tabdl", "среднее рангов MLP с PLE и FT-Transformer", 3, "tabdl/combine.py"),
    }
    nl = j(DIV / "base.json")["NL"]["V8"]
    c5 = lambda x: f"{float(x):+.5f}".replace(".", ",")
    c4 = lambda x: f"{float(x):.4f}".replace(".", ",")
    add(epoch=STRICT, group="Новый участник смеси: модель другого рода", hypothesis="База замера: смесь по рангам сети и LightGBM (вариант s6) поровну",
        variant="сеть + LightGBM", model="смесь по рангам", seed_agg=AVG, window="V8", auc=nl, decision="база",
        rules="да (src/strict/audit.py)", script="scratch/div/member_eval.py --base", source="scratch/div/base.json [NL/V8]")
    for r in csv.DictReader((DIV / "results.csv").open(encoding="utf-8")):
        d, var, seeds, script = DV[r["name"]]
        add(epoch=STRICT, group="Новый участник смеси: модель другого рода", hypothesis=DH[d], variant=var,
            model="смесь по рангам: сеть + LightGBM + участник", seeds=seeds, seed_agg=AVG, window="V8",
            auc=nl + float(r["NL_gain_V8"]), base_auc=nl, decision="не взяли",
            rules="да: обучение только на строках train, входы из матриц конвейера или с теми же границами",
            script=f"scratch/div/{script}", source=f"scratch/div/results.csv [{r['name']}]",
            note=(f"участник один: AUC {c4(r['auc_V8'])} на V8 и {c4(r['auc_V'])} на V; корреляция рангов с LightGBM "
                  f"{float(r['corr_lgb']):.3f}, с сетью {float(r['corr_nn']):.3f}; вес участника {r['NL_a']}; прирост смеси "
                  f"{c5(r['NL_gain_V8'])}, интервал 0,95 [{c5(r['NL_lo'])}; {c5(r['NL_hi'])}], парный бутстреп по пользователям; "
                  f"на последних 8 ч val {c5(r['NL_gain_late'])}").replace("0.", "0,"))

# ------------------------------------------------------------------ прогоны конвейера src/strict
# Строки пишет сам конвейер (src/strict/pipeline.py, функция register) после каждого прогона со смесью;
# здесь они дописываются в конец реестра как есть, номер строки ставится ниже.
RUNS = ROOT / "results/pipeline_runs.csv"
if RUNS.exists():
    for r in csv.DictReader(RUNS.open(encoding="utf-8")):
        add(**{k: v for k, v in r.items() if k != "id"})

# ------------------------------------------------------------------ запись
for i, r in enumerate(rows, 1):
    r["id"] = i
out = ROOT / "results/experiments.csv"
with out.open("w", newline="", encoding="utf-8") as fh:
    wr = csv.DictWriter(fh, fieldnames=COLS)
    wr.writeheader()
    for r in rows:
        r = dict(r)
        for k in ("auc", "base_auc", "delta"):
            if r[k] != "":
                r[k] = f"{r[k]:.5f}"
        wr.writerow(r)
print(len(rows), "строк ->", out)
