import argparse
import glob
import os
import sys
import time
import warnings

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# Константы
LABEL_COL = "Label"
BENIGN_LABEL = "BENIGN"
RANDOM_STATE = 42
TEST_SIZE = 0.25
K_FEATURES = 50
RF_N_EST = 100
ISO_N_EST = 300
ISO_CONTAM = 0.15
OUTPUT_DIR = "results"

# Стандартные файлы CICIDS2017
MONDAY_FILE = "Monday-WorkingHours.pcap_ISCX.csv"
CICIDS_ATTACK_FILES = [
    "Tuesday-WorkingHours.pcap_ISCX.csv",
    "Wednesday-WorkingHours.pcap_ISCX.csv",
    "Thursday-WorkingHours-Morning-WebAttacks.pcap_ISCX.csv",
    "Thursday-WorkingHours-Afternoon-Infilteration.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv",
    "Friday-WorkingHours-Afternoon-PortScan.pcap_ISCX.csv",
    "Friday-WorkingHours-Morning.pcap_ISCX.csv",
]

FEATURES_LIST = [
    "Destination Port", "Flow Duration", "Total Fwd Packets", "Total Backward Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets", "Fwd Packet Length Max",
    "Fwd Packet Length Min", "Fwd Packet Length Mean", "Fwd Packet Length Std",
    "Bwd Packet Length Max", "Bwd Packet Length Min", "Bwd Packet Length Mean",
    "Bwd Packet Length Std", "Flow Bytes/s", "Flow Packets/s", "Flow IAT Mean",
    "Flow IAT Std", "Flow IAT Max", "Flow IAT Min", "Fwd IAT Total",
    "Fwd IAT Mean", "Fwd IAT Std", "Fwd IAT Max", "Fwd IAT Min",
    "Bwd IAT Total", "Bwd IAT Mean", "Bwd IAT Std", "Bwd IAT Max",
    "Bwd IAT Min", "Fwd PSH Flags", "Bwd PSH Flags", "Fwd URG Flags",
    "Bwd URG Flags", "Fwd Header Length", "Bwd Header Length", "Fwd Packets/s",
    "Bwd Packets/s", "Min Packet Length", "Max Packet Length", "Packet Length Mean",
    "Packet Length Std", "Packet Length Variance", "FIN Flag Count", "SYN Flag Count",
    "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Header Length", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk", "Bwd Avg Packets/Bulk",
    "Bwd Avg Bulk Rate", "Subflow Fwd Packets", "Subflow Fwd Bytes", "Subflow Bwd Packets",
    "Subflow Bwd Bytes", "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
    "min_seg_size_forward", "Active Mean", "Active Std", "Active Max",
    "Active Min", "Idle Mean", "Idle Std", "Idle Max",
    "Idle Min", "Label"
]


# Утилиты

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


# Загрузка и предобработка

def load_csv(filepath: str) -> pd.DataFrame:
    log(f"  Чтение: {filepath}")
    df = pd.read_csv(filepath, low_memory=False)
    df.columns = df.columns.str.strip()
    return df


def load_monday(filepath: str) -> pd.DataFrame:
    log("Загрузка Monday (нормальный трафик) ...")
    df = load_csv(filepath)
    log(f"  Записей: {len(df):,}  |  Метки: {df[LABEL_COL].str.strip().unique()}")
    return df


def load_attack_files(filepaths: list[str]) -> pd.DataFrame:
    if not filepaths:
        return pd.DataFrame()
    log("Загрузка файлов с атакующим трафиком ...")
    df = pd.concat([load_csv(fp) for fp in filepaths], ignore_index=True)
    log(f"  Всего записей: {len(df):,}")
    return df


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    n = len(df)
    df = df.replace([np.inf, -np.inf], np.nan).dropna().reset_index(drop=True)
    log(f"  Предобработка: {n:,} → {len(df):,} (удалено {n - len(df):,})")
    return df


def get_feature_cols(df: pd.DataFrame) -> list[str]:
    return [c for c in df.columns if c != LABEL_COL and pd.api.types.is_numeric_dtype(df[c])]


def select_features(X_train, y_train, feature_names, k=K_FEATURES):
    sel = SelectKBest(f_classif, k=k).fit(X_train, y_train)
    chosen = [feature_names[i] for i in sel.get_support(indices=True)]
    log(f"  SelectKBest: выбрано {len(chosen)} из {len(feature_names)} признаков")
    return sel, chosen


# Random Forest

def train_random_forest(X_train, y_train, n_estimators=RF_N_EST) -> RandomForestClassifier:
    log(f"Обучение Random Forest (n_estimators={n_estimators}) ...")
    t0 = time.time()
    rf = RandomForestClassifier(
        n_estimators=n_estimators, class_weight="balanced",
        n_jobs=-1, random_state=RANDOM_STATE,
    )
    rf.fit(X_train, y_train)
    log(f"  Обучение завершено за {time.time() - t0:.1f} с")
    return rf


def cross_validate_rf(rf, X, y, cv=5) -> None:
    log(f"Кросс-валидация RF ({cv}-fold) ...")
    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=RANDOM_STATE)
    scores = cross_val_score(rf, X, y, cv=skf, scoring="f1_macro", n_jobs=-1)
    log(f"  F1-macro: {scores.mean():.4f} ± {scores.std():.4f}  (folds: {np.round(scores, 4)})")


def evaluate_rf(rf, X_test, y_test, le, output_dir) -> dict:
    log("\n========== Random Forest — оценка ==========")

    t0 = time.time()
    y_pred = rf.predict(X_test)
    infer_ms = (time.time() - t0) / len(X_test) * 1000

    # Мультиклассовые метрики
    acc = accuracy_score(y_test, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_test, y_pred, average="macro", zero_division=0)
    log(f"  Accuracy       : {acc:.4f}")
    log(f"  Precision macro: {p:.4f}")
    log(f"  Recall macro   : {r:.4f}")
    log(f"  F1-score macro : {f1:.4f}")
    log(f"  Инференс       : {infer_ms:.3f} мс/запись")
    print("\n" + classification_report(y_test, y_pred, target_names=le.classes_, zero_division=0))

    # Бинарные метрики (BENIGN vs ATTACK)
    benign_enc = le.transform([BENIGN_LABEL])[0]
    y_bin_true = (y_test != benign_enc).astype(int)
    y_bin_pred = (y_pred != benign_enc).astype(int)
    n_attacks = int(y_bin_true.sum())
    n_normal = int((y_bin_true == 0).sum())
    n_detected = int(((y_bin_pred == 1) & (y_bin_true == 1)).sum())
    n_fp = int(((y_bin_pred == 1) & (y_bin_true == 0)).sum())
    log(f"  Обнаружено атак  : {n_detected}/{n_attacks} ({100 * n_detected / max(n_attacks, 1):.1f} %)")
    log(f"  Ложные срабатыв. : {n_fp}/{n_normal} ({100 * n_fp / max(n_normal, 1):.2f} %)")

    # AUC-ROC
    y_prob_attack = 1.0 - rf.predict_proba(X_test)[:, benign_enc]
    auc = roc_auc_score(y_bin_true, y_prob_attack)
    log(f"  AUC-ROC          : {auc:.4f}")

    _plot_confusion_matrix(y_test, y_pred, le.classes_,
                           "Random Forest — Матрица ошибок",
                           os.path.join(output_dir, "rf_confusion_matrix.png"))
    _plot_feature_importance(rf, output_dir)
    _plot_roc(y_bin_true, y_prob_attack,
              f"Random Forest — ROC (AUC={auc:.3f})",
              os.path.join(output_dir, "rf_roc.png"))

    return {
        "accuracy": acc, "precision": p, "recall": r, "f1": f1,
        "auc": auc, "infer_ms": infer_ms,
        "detected_attacks": f"{n_detected}/{n_attacks}",
        "false_positives": f"{n_fp}/{n_normal}",
    }


# Isolation Forest

def train_isolation_forest(X_train, n_estimators=ISO_N_EST, contamination=ISO_CONTAM) -> IsolationForest:
    log(f"Обучение Isolation Forest (n_estimators={n_estimators}, contamination={contamination}) ...")
    t0 = time.time()
    iso = IsolationForest(
        n_estimators=n_estimators, contamination=contamination,
        max_samples="auto", random_state=RANDOM_STATE, n_jobs=-1,
    )
    iso.fit(X_train)
    log(f"  Обучение завершено за {time.time() - t0:.1f} с")
    return iso


def evaluate_isolation_forest(iso, X_test, y_binary_true, output_dir) -> dict:
    log("\n========== Isolation Forest — оценка ==========")

    t0 = time.time()
    y_pred = (iso.predict(X_test) == -1).astype(int)
    infer_ms = (time.time() - t0) / len(X_test) * 1000

    acc = accuracy_score(y_binary_true, y_pred)
    p, r, f1, _ = precision_recall_fscore_support(y_binary_true, y_pred, average="binary", zero_division=0)
    n_attacks = int(y_binary_true.sum())
    n_normal = int((y_binary_true == 0).sum())
    n_detected = int(((y_pred == 1) & (y_binary_true == 1)).sum())
    n_fp = int(((y_pred == 1) & (y_binary_true == 0)).sum())

    log(f"  Accuracy          : {acc:.4f}")
    log(f"  Precision         : {p:.4f}")
    log(f"  Recall (Det.Rate) : {r:.4f}")
    log(f"  F1-score          : {f1:.4f}")
    log(f"  Обнаружено атак   : {n_detected}/{n_attacks} ({100 * n_detected / max(n_attacks, 1):.1f} %)")
    log(f"  Ложные срабатыв.  : {n_fp}/{n_normal} ({100 * n_fp / max(n_normal, 1):.2f} %)")
    log(f"  Инференс          : {infer_ms:.3f} мс/запись")

    _plot_confusion_matrix(y_binary_true, y_pred, ["BENIGN", "ATTACK"],
                           "Isolation Forest — Матрица ошибок (бинарная)",
                           os.path.join(output_dir, "iso_confusion_matrix.png"))

    scores = -iso.score_samples(X_test)
    if len(np.unique(y_binary_true)) < 2:
        log("  AUC-ROC           : н/д (в тестовой выборке только один класс)")
        log("  Подсказка: передайте файлы атак через --attacks или --all.")
        auc = float("nan")
    else:
        auc = roc_auc_score(y_binary_true, scores)
        log(f"  AUC-ROC           : {auc:.4f}")
        _plot_roc(y_binary_true, scores,
                  f"Isolation Forest — ROC (AUC={auc:.3f})",
                  os.path.join(output_dir, "iso_roc.png"))

    _plot_anomaly_scores(scores, y_binary_true, output_dir)

    return {
        "accuracy": acc, "precision": p, "recall": r, "f1": f1,
        "auc": auc, "infer_ms": infer_ms,
        "detected_attacks": f"{n_detected}/{n_attacks}",
        "false_positives": f"{n_fp}/{n_normal}",
    }


# Графики

def _plot_confusion_matrix(y_true, y_pred, class_names, title, filename) -> None:
    n = len(class_names)
    fig, ax = plt.subplots(figsize=(max(6, n), max(5, n - 1)))
    ConfusionMatrixDisplay(confusion_matrix(y_true, y_pred), display_labels=class_names).plot(
        ax=ax, colorbar=True, cmap="Blues", values_format="d"
    )
    ax.set_title(title, fontsize=13, pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=8)
    plt.yticks(fontsize=8)
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    log(f"  Матрица ошибок сохранена: {filename}")


def _plot_feature_importance(rf, output_dir, top_n=20) -> None:
    importances = rf.feature_importances_
    names = getattr(rf, "feature_names_in_", None) or [f"{FEATURES_LIST[i - 1]}" for i in range(len(importances))]
    idx = np.argsort(importances)[::-1][:top_n]
    fig, ax = plt.subplots(figsize=(9, 6))
    ax.barh(range(top_n), importances[idx[::-1]], color="steelblue")
    ax.set_yticks(range(top_n))
    ax.set_yticklabels([names[i] for i in idx[::-1]], fontsize=8)
    ax.set_xlabel("Важность признака (среднее снижение примесей)")
    ax.set_title(f"Random Forest — Топ-{top_n} важных признаков")
    plt.tight_layout()
    fname = os.path.join(output_dir, "rf_feature_importance.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    log(f"  Важность признаков сохранена: {fname}")


def _plot_roc(y_true, y_score, title, filename) -> None:
    fpr, tpr, _ = roc_curve(y_true, y_score)
    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, lw=2, label=f"AUC = {roc_auc_score(y_true, y_score):.4f}")
    ax.plot([0, 1], [0, 1], "k--", lw=1)
    ax.set(xlabel="False Positive Rate", ylabel="True Positive Rate", title=title)
    ax.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(filename, dpi=150)
    plt.close()
    log(f"  ROC-кривая сохранена: {filename}")


def _plot_anomaly_scores(scores, y_true, output_dir) -> None:
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(scores[y_true == 0], bins=60, alpha=0.6, color="steelblue", label="BENIGN")
    ax.hist(scores[y_true == 1], bins=60, alpha=0.6, color="tomato", label="ATTACK")
    ax.set(xlabel="Anomaly score (выше = аномальнее)", ylabel="Количество потоков",
           title="Isolation Forest — распределение anomaly score")
    ax.legend()
    plt.tight_layout()
    fname = os.path.join(output_dir, "iso_score_distribution.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    log(f"  Распределение оценок сохранено: {fname}")


def plot_class_distribution(y_raw, output_dir) -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    y_raw.value_counts().sort_values(ascending=False).plot(kind="bar", ax=ax, color="steelblue")
    ax.set(xlabel="Класс", ylabel="Количество потоков",
           title="Распределение классов в датасете CICIDS2017")
    plt.xticks(rotation=45, ha="right", fontsize=9)
    plt.tight_layout()
    fname = os.path.join(output_dir, "class_distribution.png")
    plt.savefig(fname, dpi=150)
    plt.close()
    log(f"  Распределение классов сохранено: {fname}")


# Сохранение

def save_summary(rf_metrics, iso_metrics, selected_features, output_dir) -> None:
    rows = [{"Модель": name, **m} for name, m in
            [("Random Forest", rf_metrics), ("Isolation Forest", iso_metrics)] if m]
    if rows:
        fname = os.path.join(output_dir, "metrics_summary.csv")
        pd.DataFrame(rows).to_csv(fname, index=False)
        log(f"  Итоговые метрики сохранены: {fname}")

    feat_fname = os.path.join(output_dir, "selected_features.txt")
    with open(feat_fname, "w", encoding="utf-8") as fh:
        fh.write("\n".join(selected_features))
    log(f"  Список признаков сохранён: {feat_fname}")


# Main

def main(monday_path: str, attack_paths: list[str], output_dir: str = OUTPUT_DIR) -> None:
    ensure_dir(output_dir)
    log("=" * 60)
    log("Система обнаружения аномалий в сетевом трафике (CICIDS2017)")
    log("=" * 60)

    df_monday = preprocess(load_monday(monday_path))
    has_attacks = bool(attack_paths)
    df_attacks = preprocess(load_attack_files(attack_paths)) if has_attacks else pd.DataFrame()

    scaler = StandardScaler()
    selector = None

    if has_attacks:
        df_all = pd.concat([df_monday, df_attacks], ignore_index=True)
        feature_cols = get_feature_cols(df_all)
        X_raw = df_all[feature_cols].values
        y_raw = df_all[LABEL_COL]
        log(f"\nОбщий датасет: {len(X_raw):,} записей, {len(feature_cols)} признаков")
        plot_class_distribution(y_raw, output_dir)

        le = LabelEncoder()
        y_enc = le.fit_transform(y_raw.str.strip())
        log(f"Классы ({len(le.classes_)}): {list(le.classes_)}")

        X_tr_raw, X_te_raw, y_train, y_test = train_test_split(
            X_raw, y_enc, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y_enc
        )
        X_tr = scaler.fit_transform(X_tr_raw)
        X_te = scaler.transform(X_te_raw)

        selector, selected_features = select_features(X_tr, y_train, feature_cols)
        X_tr_sel = selector.transform(X_tr)
        X_te_sel = selector.transform(X_te)

        rf = train_random_forest(X_tr_sel, y_train)
        rf_metrics = evaluate_rf(rf, X_te_sel, y_test, le, output_dir)

        MAX_CV = 100_000
        if len(X_tr_sel) > MAX_CV:
            idx = np.random.choice(len(X_tr_sel), MAX_CV, replace=False)
            cross_validate_rf(rf, X_tr_sel[idx], y_train[idx])
        else:
            cross_validate_rf(rf, X_tr_sel, y_train)

        benign_enc = le.transform([BENIGN_LABEL])[0]
        y_bin_true = (y_test != benign_enc).astype(int)

    else:
        log("Файлы атак не указаны — пропуск Random Forest.")
        feature_cols = get_feature_cols(df_monday)
        selected_features = feature_cols[:K_FEATURES]
        rf_metrics = None

        X_all = scaler.fit_transform(df_monday[feature_cols].values)[:, :K_FEATURES]
        X_tr_sel, X_te_sel, _, _ = train_test_split(
            X_all, np.zeros(len(X_all)), test_size=TEST_SIZE, random_state=RANDOM_STATE
        )
        y_bin_true = np.zeros(len(X_te_sel), dtype=int)

    # Isolation Forest обучается только на нормальном трафике понедельника
    X_mon = scaler.transform(df_monday[feature_cols].values)
    X_mon_sel = selector.transform(X_mon) if selector else X_mon[:, :K_FEATURES]

    iso = train_isolation_forest(X_mon_sel)
    iso_metrics = evaluate_isolation_forest(iso, X_te_sel, y_bin_true, output_dir)

    save_summary(rf_metrics, iso_metrics, selected_features, output_dir)
    log("\n" + "=" * 60)
    log(f"Все результаты сохранены в папке: ./{output_dir}/")
    log("=" * 60)


# CLI

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Обнаружение аномалий в сетевом трафике (CICIDS2017)",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Примеры:

  # Все датасеты из одной папки (RF + IF):
  python main.py --all --data_dir /path/to/cicids2017/

  # Только нормальный трафик (только Isolation Forest):
  python main.py --monday Monday-WorkingHours.pcap_ISCX.csv

  # Явное указание файлов атак:
  python main.py --monday Monday.csv --attacks Tuesday.csv Wednesday.csv

  # Glob-паттерн:
  python main.py --monday Monday.csv --glob "data/[^M]*.csv"
        """,
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--all", dest="use_all", action="store_true",
                     help="Использовать все стандартные датасеты CICIDS2017 из --data_dir")
    src.add_argument("--monday", metavar="FILE",
                     help="CSV-файл Monday (BENIGN-трафик)")

    parser.add_argument("--data_dir", default=".", metavar="DIR",
                        help="Папка с CSV-файлами CICIDS2017 (используется с --all, по умолчанию: .)")
    parser.add_argument("--attacks", nargs="*", default=[], metavar="FILE",
                        help="CSV-файлы с атакующим трафиком")
    parser.add_argument("--glob", dest="attacks_glob", metavar="PATTERN",
                        help="Glob-паттерн для файлов атак (например 'data/[^M]*.csv')")
    parser.add_argument("--output_dir", default=OUTPUT_DIR, metavar="DIR",
                        help=f"Папка для результатов (по умолчанию: {OUTPUT_DIR})")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    if args.use_all:
        monday_path = os.path.join(args.data_dir, MONDAY_FILE)
        attack_files = [
            os.path.join(args.data_dir, f) for f in CICIDS_ATTACK_FILES
            if os.path.isfile(os.path.join(args.data_dir, f))
        ]
        if not attack_files:
            log("Предупреждение: файлы атак в --data_dir не найдены, будет запущен только IF.")
    else:
        if not args.monday:
            print("[ОШИБКА] Укажите --monday <файл> или используйте --all.", file=sys.stderr)
            sys.exit(1)
        monday_path = args.monday
        attack_files = list(args.attacks)
        if args.attacks_glob:
            attack_files += sorted(glob.glob(args.attacks_glob))
        attack_files = [f for f in attack_files
                        if os.path.abspath(f) != os.path.abspath(monday_path)]

    if not os.path.isfile(monday_path):
        print(f"[ОШИБКА] Файл не найден: {monday_path}", file=sys.stderr)
        sys.exit(1)

    main(monday_path=monday_path, attack_paths=attack_files, output_dir=args.output_dir)
