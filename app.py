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

    # -- распределение классов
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

    # -- тепловая карта корреляции (первые 8 признаков)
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
  <div style="background:linear-gradient(135deg,#1e40af,#3b82f6);border-radius:14px;padding:22px 16px;text-align:center;box-shadow:0 4px 15px rgba(59,130,246,.35);">
    <div style="color:#bfdbfe;font-size:12px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;margin-bottom:8px;">Accuracy</div>
    <div style="color:#fff;font-size:30px;font-weight:800;">{acc:.4f}</div>
  </div>
  <div style="background:linear-gradient(135deg,#065f46,#10b981);border-radius:14px;padding:22px 16px;text-align:center;box-shadow:0 4px 15px rgba(16,185,129,.35);">
    <div style="color:#a7f3d0;font-size:12px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;margin-bottom:8px;">Precision</div>
    <div style="color:#fff;font-size:30px;font-weight:800;">{prec:.4f}</div>
  </div>
  <div style="background:linear-gradient(135deg,#7c2d12,#f97316);border-radius:14px;padding:22px 16px;text-align:center;box-shadow:0 4px 15px rgba(249,115,22,.35);">
    <div style="color:#fed7aa;font-size:12px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;margin-bottom:8px;">Recall</div>
    <div style="color:#fff;font-size:30px;font-weight:800;">{rec:.4f}</div>
  </div>
  <div style="background:linear-gradient(135deg,#4a1d96,#8b5cf6);border-radius:14px;padding:22px 16px;text-align:center;box-shadow:0 4px 15px rgba(139,92,246,.35);">
    <div style="color:#ddd6fe;font-size:12px;font-weight:600;letter-spacing:.05em;text-transform:uppercase;margin-bottom:8px;">F1-Score</div>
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
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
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
    bars = ax.barh(range(len(idx)), imp[idx], color=colors, edgecolor="none", height=0.65)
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
    ax.plot(tr_sz, tr_m, "o-", color=PALETTE[2], lw=2.5, label="Обучение", ms=6)
    ax.fill_between(tr_sz, tr_m - tr_s, tr_m + tr_s, alpha=0.18, color=PALETTE[2])
    ax.plot(tr_sz, vl_m, "s-", color=PALETTE[1], lw=2.5, label="Кросс-валидация (5-fold)", ms=6)
    ax.fill_between(tr_sz, vl_m - vl_s, vl_m + vl_s, alpha=0.18, color=PALETTE[1])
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

/* Заголовок */
#header { text-align:center; padding: 28px 0 16px; }
#header h1 { font-size: 2rem; font-weight: 800; letter-spacing:-.5px;
  background: linear-gradient(90deg,#60a5fa,#a78bfa,#34d399);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent; }
#header p { color: #94a3b8; font-size: .95rem; margin-top: 4px; }

/* Панели */
.gr-block, .gr-box, .gr-group { border-radius: 14px !important; }
.label-text { color: #94a3b8 !important; font-size: .82rem !important; font-weight:600; letter-spacing:.04em; text-transform:uppercase; }
.gr-slider input[type=range]::-webkit-slider-thumb { background:#3b82f6; }

/* Кнопка */
#train-btn { background: linear-gradient(135deg,#2563eb,#7c3aed) !important;
  border: none !important; color: white !important; font-size: 1rem !important;
  font-weight: 700 !important; border-radius: 10px !important;
  padding: 14px 0 !important; letter-spacing:.03em;
  box-shadow: 0 4px 20px rgba(99,102,241,.45) !important;
  transition: transform .15s, box-shadow .15s !important; }
#train-btn:hover { transform: translateY(-2px);
  box-shadow: 0 6px 28px rgba(99,102,241,.6) !important; }

/* Вкладки */
.tab-nav button { color: #94a3b8 !important; font-weight: 600 !important; }
.tab-nav button.selected { color: #60a5fa !important;
  border-bottom: 2px solid #60a5fa !important; }

/* Таблица */
.gr-dataframe table { font-size: .82rem; }
.gr-dataframe thead th { background: #1e293b; color: #60a5fa; font-weight: 700; }
.gr-dataframe tbody tr:nth-child(even) { background: #1e293b80; }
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
        <p>Лабораторная работа &nbsp;|&nbsp; Демонстрация модели машинного обучения</p>
        """)

    with gr.Tabs():

        # ── Вкладка 1 ─────────────────────────────────────────────────────
        with gr.TabItem("О датасете"):
            info_md, sample_df = build_dataset_tab()
            gr.Markdown(info_md)

            with gr.Row():
                with gr.Column():
                    gr.Markdown("#### Первые записи датасета")
                    gr.Dataframe(
                        value=sample_df,
                        wrap=False,
                    )
                with gr.Column():
                    pass  # пустая колонка для центровки

            gr.Markdown("#### Визуальный анализ данных")
            overview_plot = gr.Plot(label="")
            demo.load(plot_overview, outputs=overview_plot)

        # ── Вкладка 2 ─────────────────────────────────────────────────────
        with gr.TabItem("Обучение модели"):
            with gr.Row():

                # Гиперпараметры
                with gr.Column(scale=1):
                    gr.Markdown("### Гиперпараметры")
                    n_estimators = gr.Slider(
                        minimum=10, maximum=500, value=100, step=10,
                        label="n_estimators — число деревьев",
                    )
                    max_depth = gr.Slider(
                        minimum=0, maximum=30, value=0, step=1,
                        label="max_depth (0 = без ограничения)",
                    )
                    min_samples_split = gr.Slider(
                        minimum=2, maximum=20, value=2, step=1,
                        label="min_samples_split",
                    )
                    min_samples_leaf = gr.Slider(
                        minimum=1, maximum=10, value=1, step=1,
                        label="min_samples_leaf",
                    )
                    criterion = gr.Radio(
                        choices=["gini", "entropy", "log_loss"],
                        value="gini",
                        label="Критерий разбиения",
                    )
                    gr.Markdown("---")
                    gr.Markdown("### Разделение данных")
                    test_size = gr.Slider(
                        minimum=10, maximum=40, value=20, step=5,
                        label="Размер тестовой выборки (%)",
                    )
                    random_state = gr.Slider(
                        minimum=0, maximum=99, value=42, step=1,
                        label="Random state",
                    )
                    gr.Markdown("<br>")
                    train_btn = gr.Button("Обучить модель", elem_id="train-btn")

                # Метрики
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
                inputs=[
                    n_estimators, max_depth, min_samples_split,
                    min_samples_leaf, criterion, test_size, random_state,
                ],
                outputs=[metrics_out, cm_plot, roc_plot, fi_plot, lc_plot],
            )

if __name__ == "__main__":
    demo.launch(server_name="127.0.0.1", server_port=7860, share=False)
