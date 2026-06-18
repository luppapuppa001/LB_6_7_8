# ОТЧЁТ ПО ЛАБОРАТОРНОЙ РАБОТЕ

---

## 1. Цель работы

Изучение возможностей демонстрации моделей машинного обучения с помощью
веб-приложений. Разработка интерактивного макета, позволяющего задавать
гиперпараметры алгоритма, производить обучение и просматривать результаты,
в том числе в виде графиков.

---

## 2. Описание задания

**Вариант 1.** Макет должен быть реализован для одной модели машинного
обучения. Макет должен позволять задавать гиперпараметры алгоритма,
производить обучение, осуществлять просмотр результатов обучения, в том
числе в виде графиков.

### Выбранная модель

**Random Forest Classifier** (Случайный лес) — ансамблевый метод обучения,
строящий множество деревьев решений и агрегирующий их предсказания путём
голосования большинства.

### Используемый датасет

**Breast Cancer Wisconsin** — классический медицинский датасет из библиотеки
`scikit-learn`, предназначенный для бинарной классификации злокачественных и
доброкачественных опухолей молочной железы.

| Характеристика | Значение |
|---|---|
| Число образцов | 569 |
| Число признаков | 30 |
| Классы | Злокачественная (212), Доброкачественная (357) |
| Тип задачи | Бинарная классификация |

Признаки вычислены из оцифрованных изображений пункционной биопсии:
радиус, текстура, периметр, площадь, гладкость и другие характеристики
клеточных ядер опухоли.

### Используемый фреймворк

**Gradio** — Python-библиотека для быстрого создания веб-интерфейсов к
моделям машинного обучения.

---

## 3. Описание разработанного приложения

### 3.1 Структура интерфейса

Приложение реализовано в виде двухвкладочного веб-интерфейса:

- **Вкладка «О датасете»** — описание набора данных, таблица с первыми
  записями, гистограмма распределения классов, тепловая карта корреляции
  признаков.
- **Вкладка «Обучение модели»** — панель гиперпараметров, кнопка запуска
  обучения, блок метрик и четыре диагностических графика.

### 3.2 Настраиваемые гиперпараметры

| Параметр | Описание |
|---|---|
| `n_estimators` | Количество деревьев в ансамбле (10 – 500) |
| `max_depth` | Максимальная глубина дерева, 0 = без ограничения (0 – 30) |
| `min_samples_split` | Минимальное число образцов для разбиения узла (2 – 20) |
| `min_samples_leaf` | Минимальное число образцов в листовом узле (1 – 10) |
| `criterion` | Критерий разбиения: `gini`, `entropy`, `log_loss` |
| Размер тестовой выборки | Доля данных для тестирования (10 – 40 %) |
| `random_state` | Зерно генератора случайных чисел (0 – 99) |

### 3.3 Результаты обучения

Выводимые метрики:
- **Accuracy** — доля правильных ответов
- **Precision** — точность предсказаний положительного класса
- **Recall** — полнота (чувствительность)
- **F1-Score** — среднее гармоническое Precision и Recall

Выводимые графики:
- **Матрица ошибок** — тепловая карта правильных и ошибочных предсказаний
- **ROC-кривая** — графическая оценка качества модели с площадью AUC
- **Важность признаков** — топ-12 наиболее значимых признаков (по Gini)
- **Кривая обучения** — зависимость точности от объёма обучающей выборки
  с 5-кратной кросс-валидацией

---

## 4. Текст программы

**Файл:** `app.py`

```python
import gradio as gr
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, learning_curve
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc,
)
from sklearn.preprocessing import StandardScaler
import warnings
warnings.filterwarnings("ignore")

# ── Данные ──────────────────────────────────────────────────────────────────
RAW = load_breast_cancer()
X, y = RAW.data, RAW.target
FEATURE_NAMES = RAW.feature_names
CLASS_NAMES   = ["Злокачественная", "Доброкачественная"]

DARK_BG  = "#0f172a"
PANEL_BG = "#1e293b"
GRID_CLR = "#334155"
TEXT_CLR = "#e2e8f0"
SUB_CLR  = "#94a3b8"

PALETTE = ["#ef4444", "#22c55e", "#3b82f6", "#f97316", "#8b5cf6", "#06b6d4"]

plt.rcParams.update({
    "figure.facecolor":  DARK_BG,
    "axes.facecolor":    PANEL_BG,
    "axes.edgecolor":    GRID_CLR,
    "axes.labelcolor":   SUB_CLR,
    "xtick.color":       TEXT_CLR,
    "ytick.color":       TEXT_CLR,
    "text.color":        TEXT_CLR,
    "grid.color":        GRID_CLR,
    "grid.alpha":        0.4,
    "axes.titlecolor":   TEXT_CLR,
    "axes.titlesize":    14,
    "axes.titleweight":  "bold",
    "axes.labelsize":    11,
    "legend.facecolor":  PANEL_BG,
    "legend.edgecolor":  GRID_CLR,
    "legend.labelcolor": TEXT_CLR,
    "legend.fontsize":   10,
})


# ── Вкладка 1: обзор датасета ────────────────────────────────────────────────
def build_dataset_tab():
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df.insert(0, "Диагноз", pd.Series(y).map({0: "Злокачественная", 1: "Доброкачественная"}))

    info_md = f"""
### Набор данных: **Breast Cancer Wisconsin**

Классический медицинский датасет для бинарной классификации опухолей.
Признаки вычислены из оцифрованного изображения пункционной биопсии.

| Параметр | Значение |
|---|---|
| Всего образцов | **{X.shape[0]}** |
| Количество признаков | **{X.shape[1]}** |
| Злокачественных | **{int((y==0).sum())}** ({(y==0).mean()*100:.1f}%) |
| Доброкачественных | **{int((y==1).sum())}** ({(y==1).mean()*100:.1f}%) |
"""
    return info_md, df.head(8)


def plot_overview():
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    ax = axes[0]
    counts = [int((y == 0).sum()), int((y == 1).sum())]
    bars = ax.bar(CLASS_NAMES, counts, color=PALETTE[:2], width=0.45,
                  edgecolor=DARK_BG, linewidth=1.5)
    ax.set_title("Распределение классов")
    ax.set_ylabel("Количество образцов")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)
    for bar, val in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 4,
                str(val), ha="center", va="bottom", fontweight="bold", fontsize=13)

    ax = axes[1]
    corr = pd.DataFrame(X[:, :8], columns=FEATURE_NAMES[:8]).corr()
    mask = np.zeros_like(corr, dtype=bool)
    mask[np.triu_indices_from(mask, k=1)] = True
    sns.heatmap(
        corr, ax=ax, mask=mask, cmap="coolwarm", center=0, vmin=-1, vmax=1,
        annot=True, fmt=".2f", annot_kws={"size": 7},
        linewidths=0.5, linecolor=DARK_BG,
        cbar_kws={"shrink": 0.8},
    )
    ax.set_title("Корреляция признаков (первые 8)")
    ax.tick_params(labelsize=7, rotation=30)

    plt.tight_layout(pad=2)
    return fig


# ── Вкладка 2: обучение ──────────────────────────────────────────────────────
def train_model(n_estimators, max_depth, min_samples_split,
                min_samples_leaf, criterion, test_size, random_state):

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size / 100,
        random_state=int(random_state),
        stratify=y,
    )

    scaler = StandardScaler()
    Xtr = scaler.fit_transform(X_train)
    Xte = scaler.transform(X_test)

    depth = None if int(max_depth) == 0 else int(max_depth)
    clf = RandomForestClassifier(
        n_estimators=int(n_estimators),
        max_depth=depth,
        min_samples_split=int(min_samples_split),
        min_samples_leaf=int(min_samples_leaf),
        criterion=criterion,
        random_state=int(random_state),
        n_jobs=-1,
    )
    clf.fit(Xtr, y_train)

    y_pred = clf.predict(Xte)
    y_prob = clf.predict_proba(Xte)[:, 1]

    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec  = recall_score(y_test, y_pred, zero_division=0)
    f1   = f1_score(y_test, y_pred, zero_division=0)

    metrics_html = f"""
<div style="display:grid;grid-template-columns:repeat(4,1fr);gap:14px;padding:10px 4px;">
  <div style="background:linear-gradient(135deg,#1e40af,#3b82f6);border-radius:14px;
              padding:22px 16px;text-align:center;">
    <div style="color:#bfdbfe;font-size:12px;font-weight:600;">Accuracy</div>
    <div style="color:#fff;font-size:30px;font-weight:800;">{acc:.4f}</div>
  </div>
  <div style="background:linear-gradient(135deg,#065f46,#10b981);border-radius:14px;
              padding:22px 16px;text-align:center;">
    <div style="color:#a7f3d0;font-size:12px;font-weight:600;">Precision</div>
    <div style="color:#fff;font-size:30px;font-weight:800;">{prec:.4f}</div>
  </div>
  <div style="background:linear-gradient(135deg,#7c2d12,#f97316);border-radius:14px;
              padding:22px 16px;text-align:center;">
    <div style="color:#fed7aa;font-size:12px;font-weight:600;">Recall</div>
    <div style="color:#fff;font-size:30px;font-weight:800;">{rec:.4f}</div>
  </div>
  <div style="background:linear-gradient(135deg,#4a1d96,#8b5cf6);border-radius:14px;
              padding:22px 16px;text-align:center;">
    <div style="color:#ddd6fe;font-size:12px;font-weight:600;">F1-Score</div>
    <div style="color:#fff;font-size:30px;font-weight:800;">{f1:.4f}</div>
  </div>
</div>"""

    return (
        metrics_html,
        _plot_confusion(y_test, y_pred),
        _plot_roc(y_test, y_prob),
        _plot_importance(clf),
        _plot_learning(clf, Xtr, y_train),
    )


def _plot_confusion(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES,
        annot_kws={"size": 18, "fontweight": "bold"},
        linewidths=2, linecolor=DARK_BG,
        cbar_kws={"shrink": 0.75},
    )
    ax.set_title("Матрица ошибок")
    ax.set_ylabel("Истинный класс")
    ax.set_xlabel("Предсказанный класс")
    ax.tick_params(labelsize=9)
    plt.tight_layout()
    return fig


def _plot_roc(y_test, y_prob):
    fpr, tpr, _ = roc_curve(y_test, y_prob)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color=PALETTE[2], lw=2.5, label=f"AUC = {roc_auc:.4f}")
    ax.fill_between(fpr, tpr, alpha=0.12, color=PALETTE[2])
    ax.plot([0, 1], [0, 1], "--", color=SUB_CLR, lw=1.5, label="Случайный")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1.02)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC-кривая")
    ax.legend(loc="lower right")
    ax.grid(True)
    plt.tight_layout()
    return fig


def _plot_importance(clf):
    imp = clf.feature_importances_
    idx = np.argsort(imp)[::-1][:12][::-1]
    colors = plt.cm.viridis(np.linspace(0.25, 0.9, len(idx)))

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.barh(range(len(idx)), imp[idx], color=colors,
                   edgecolor="none", height=0.65)
    ax.set_yticks(range(len(idx)))
    ax.set_yticklabels([FEATURE_NAMES[i] for i in idx], fontsize=9)
    ax.set_title("Важность признаков (топ-12)")
    ax.set_xlabel("Важность (Gini)")
    ax.xaxis.grid(True); ax.set_axisbelow(True)
    for bar, val in zip(bars, imp[idx]):
        ax.text(val + 0.001, bar.get_y() + bar.get_height() / 2,
                f"{val:.3f}", va="center", fontsize=8)
    plt.tight_layout()
    return fig


def _plot_learning(clf, X_train, y_train):
    sizes = np.linspace(0.1, 1.0, 8)
    tr_sz, tr_sc, val_sc = learning_curve(
        clf, X_train, y_train, cv=5, n_jobs=-1,
        train_sizes=sizes, scoring="accuracy",
    )
    tr_m, tr_s = tr_sc.mean(1), tr_sc.std(1)
    vl_m, vl_s = val_sc.mean(1), val_sc.std(1)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(tr_sz, tr_m, "o-", color=PALETTE[2], lw=2.5,
            label="Обучение", ms=6)
    ax.fill_between(tr_sz, tr_m - tr_s, tr_m + tr_s,
                    alpha=0.18, color=PALETTE[2])
    ax.plot(tr_sz, vl_m, "s-", color=PALETTE[1], lw=2.5,
            label="Кросс-валидация (5-fold)", ms=6)
    ax.fill_between(tr_sz, vl_m - vl_s, vl_m + vl_s,
                    alpha=0.18, color=PALETTE[1])
    ax.set_xlabel("Размер обучающей выборки")
    ax.set_ylabel("Точность (Accuracy)")
    ax.set_title("Кривая обучения")
    ax.set_ylim(0.75, 1.02)
    ax.legend()
    ax.grid(True)
    plt.tight_layout()
    return fig


# ── CSS ──────────────────────────────────────────────────────────────────────
CSS = """
body, .gradio-container { background: #0f172a !important; }
.gradio-container { max-width: 1280px !important; margin: 0 auto; }
#header { text-align:center; padding: 28px 0 16px; }
#header h1 { font-size: 2rem; font-weight: 800;
  background: linear-gradient(90deg,#60a5fa,#a78bfa,#34d399);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
#header p { color: #94a3b8; font-size: .95rem; margin-top: 4px; }
#train-btn { background: linear-gradient(135deg,#2563eb,#7c3aed) !important;
  border: none !important; color: white !important; font-size: 1rem !important;
  font-weight: 700 !important; border-radius: 10px !important; }
.tab-nav button { color: #94a3b8 !important; font-weight: 600 !important; }
.tab-nav button.selected { color: #60a5fa !important;
  border-bottom: 2px solid #60a5fa !important; }
"""


# ── Интерфейс ────────────────────────────────────────────────────────────────
with gr.Blocks(theme=gr.themes.Base(
        primary_hue=gr.themes.colors.blue,
        secondary_hue=gr.themes.colors.purple,
        neutral_hue=gr.themes.colors.slate,
        font=gr.themes.GoogleFont("Inter"),
    ), css=CSS, title="ML Demo — Random Forest") as demo:

    with gr.Column(elem_id="header"):
        gr.HTML("""
        <h1>Random Forest Classifier</h1>
        <p>Лабораторная работа | Демонстрация модели машинного обучения</p>
        """)

    with gr.Tabs():

        with gr.TabItem("О датасете"):
            info_md, sample_df = build_dataset_tab()
            gr.Markdown(info_md)
            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Первые записи датасета")
                    gr.Dataframe(value=sample_df, wrap=False)
                with gr.Column():
                    pass
            gr.Markdown("#### Визуальный анализ данных")
            overview_plot = gr.Plot(label="")
            demo.load(plot_overview, outputs=overview_plot)

        with gr.TabItem("Обучение модели"):
            with gr.Row():
                with gr.Column(scale=1):
                    gr.Markdown("### Гиперпараметры")
                    n_estimators = gr.Slider(
                        minimum=10, maximum=500, value=100, step=10,
                        label="n_estimators — число деревьев")
                    max_depth = gr.Slider(
                        minimum=0, maximum=30, value=0, step=1,
                        label="max_depth (0 = без ограничения)")
                    min_samples_split = gr.Slider(
                        minimum=2, maximum=20, value=2, step=1,
                        label="min_samples_split")
                    min_samples_leaf = gr.Slider(
                        minimum=1, maximum=10, value=1, step=1,
                        label="min_samples_leaf")
                    criterion = gr.Radio(
                        choices=["gini", "entropy", "log_loss"],
                        value="gini", label="Критерий разбиения")
                    gr.Markdown("---")
                    gr.Markdown("### Разделение данных")
                    test_size = gr.Slider(
                        minimum=10, maximum=40, value=20, step=5,
                        label="Размер тестовой выборки (%)")
                    random_state = gr.Slider(
                        minimum=0, maximum=99, value=42, step=1,
                        label="Random state")
                    gr.Markdown("<br>")
                    train_btn = gr.Button("Обучить модель", elem_id="train-btn")

                with gr.Column(scale=2):
                    gr.Markdown("### Метрики качества")
                    metrics_out = gr.HTML()
                    with gr.Row():
                        cm_plot  = gr.Plot(label="Матрица ошибок")
                        roc_plot = gr.Plot(label="ROC-кривая")
                    with gr.Row():
                        fi_plot  = gr.Plot(label="Важность признаков")
                        lc_plot  = gr.Plot(label="Кривая обучения")

            train_btn.click(
                fn=train_model,
                inputs=[n_estimators, max_depth, min_samples_split,
                        min_samples_leaf, criterion, test_size, random_state],
                outputs=[metrics_out, cm_plot, roc_plot, fi_plot, lc_plot],
            )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
```

---

## 5. Экранные формы с примерами выполнения

### 5.1 Вкладка «О датасете» — информация и таблица данных

При открытии приложения автоматически загружается вкладка **«О датасете»**.
В верхней части отображается карточка с ключевыми характеристиками набора
данных и прокручиваемая таблица с первыми 8 записями.

![Вкладка «О датасете» — информация о датасете и таблица](ScreenShots/img.png)

**Описание элементов на скриншоте:**

- Заголовок приложения — «Random Forest Classifier» с градиентным оформлением
  и подзаголовком «Лабораторная работа | Демонстрация модели машинного обучения»
- Навигационные вкладки: «О датасете» (активна) и «Обучение модели»
- Информационная таблица датасета:
  - Всего образцов: **569**
  - Количество признаков: **30**
  - Злокачественных: **212 (37.3 %)**
  - Доброкачественных: **357 (62.7 %)**
- Таблица первых 8 записей датасета с численными значениями признаков
  (`symmetry error`, `fractal dimension error`, `worst radius`, `worst texture`
  и другие). Таблица поддерживает горизонтальную прокрутку для просмотра
  всех 30 признаков

### 5.2 Вкладка «О датасете» — визуальный анализ данных

В нижней части вкладки расположены два аналитических графика, строящихся
автоматически при загрузке страницы.

![Вкладка «О датасете» — графики визуального анализа](ScreenShots/img_1.png)

**Описание графиков на скриншоте:**

**Гистограмма «Распределение классов» (левый график):**
- Красный столбец — **212** злокачественных образцов (класс 0)
- Зелёный столбец — **357** доброкачественных образцов (класс 1)
- Датасет несбалансирован в соотношении примерно 37:63, что типично для
  медицинских задач диагностики

**Тепловая карта «Корреляция признаков» (правый график):**
- Показана нижняя треугольная матрица корреляций первых 8 признаков
  (`mean radius`, `mean texture`, `mean perimeter`, `mean area`,
  `mean smoothness`, `mean compactness`, `mean concavity`, `mean concave points`)
- Тёмно-красный цвет соответствует корреляции, близкой к +1
- Наблюдается очень высокая корреляция между `mean radius`, `mean perimeter`
  и `mean area` (значения 0.99–1.00), что означает мультиколлинеарность
  этих признаков. Алгоритм Random Forest устойчив к этому эффекту

### 5.3 Вкладка «Обучение модели» — результаты обучения

После перехода на вкладку **«Обучение модели»**, настройки гиперпараметров
и нажатия кнопки **«Обучить модель»** в правой части появляются метрики
и четыре диагностических графика.

![Вкладка «Обучение модели» — гиперпараметры и результаты](ScreenShots/img_2.png)

**Использованные гиперпараметры (левая панель):**

| Параметр | Значение |
|---|---|
| n_estimators | 100 |
| max_depth | 0 (без ограничения) |
| min_samples_split | 2 |
| min_samples_leaf | 1 |
| Критерий разбиения | gini |
| Размер тестовой выборки | 20 % |
| Random state | 42 |

**Полученные метрики:**

| Метрика | Значение |
|---|---|
| Accuracy | **0.9561** |
| Precision | **0.9589** |
| Recall | **0.9722** |
| F1-Score | **0.9655** |

**Матрица ошибок:**
- Истинно злокачественные (TN): **39**
- Ложно доброкачественные (FP): **3** — злокачественные, ошибочно
  классифицированные как доброкачественные (критически важный тип ошибки
  в медицинской диагностике)
- Ложно злокачественные (FN): **2** — доброкачественные, ошибочно
  отнесённые к злокачественным
- Истинно доброкачественные (TP): **70**
- Всего тестовых образцов: 114; правильно классифицировано: **109 (95.6 %)**

**ROC-кривая:** площадь AUC ≈ **0.9949**, что соответствует отличному
качеству разделения классов. Кривая вплотную прижата к левому верхнему
углу, что говорит о высокой чувствительности при низком уровне
ложноположительных срабатываний.

**Важность признаков (топ-12):** наибольший вклад в решение вносят
признаки, характеризующие вогнутость и размер клеточных ядер в «наихудшей»
части опухоли (`worst concave points`, `worst perimeter`, `mean concave points`).

**Кривая обучения:** обе кривые (обучение и 5-кратная кросс-валидация)
стабилизируются при объёме выборки ~350 образцов и сходятся на уровне
≈ 0.95–0.97. Малый зазор между кривыми свидетельствует об отсутствии
переобучения.

---

## 6. Выводы

В ходе лабораторной работы было разработано интерактивное веб-приложение для
демонстрации алгоритма **Random Forest** на датасете **Breast Cancer
Wisconsin** с использованием фреймворка **Gradio**.

Приложение позволяет:

1. Просматривать описание и визуальный анализ датасета.
2. Настраивать гиперпараметры алгоритма через удобный интерфейс.
3. Обучать модель нажатием одной кнопки.
4. Анализировать результаты через четыре диагностических метрики и четыре
   графика (матрица ошибок, ROC-кривая, важность признаков, кривая обучения).

Модель с параметрами по умолчанию достигла **Accuracy = 0.9561**,
**F1-Score = 0.9655** и **AUC = 0.9949**, что является высоким результатом
для задачи медицинской диагностики. Из 114 тестовых образцов допущено
только 5 ошибок. Наиболее значимыми признаками оказались характеристики,
связанные с формой и вогнутостью клеточных ядер (`worst concave points`,
`worst perimeter`, `mean concave points`).

Фреймворк **Gradio** позволяет быстро строить профессиональные
демонстрационные интерфейсы к моделям машинного обучения без знания
веб-технологий, что делает его удобным инструментом для представления
научных и учебных проектов.

---

## 7. Список использованных источников

1. Pedregosa F. et al. Scikit-learn: Machine Learning in Python // Journal of
   Machine Learning Research. — 2011. — Vol. 12. — P. 2825–2830.
2. Breiman L. Random Forests // Machine Learning. — 2001. — Vol. 45. — P. 5–32.
3. Wolberg W. H. et al. Breast Cancer Wisconsin (Diagnostic) Data Set. UCI
   Machine Learning Repository, 1995.
4. Abid A. et al. Gradio: Hassle-Free Sharing and Testing of ML Models in the
   Wild // ICML Workshop, 2019.
5. Документация Gradio. — URL: https://www.gradio.app/docs
6. Документация scikit-learn. — URL: https://scikit-learn.org/stable/
