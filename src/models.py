"""非監督式異常偵測：比較 Isolation Forest、LOF、One-Class SVM。

作法說明
--------
1. 以分層抽樣切出 test set，僅用於「評估」（標籤在真實情境不可得）。
2. 三個模型皆為非監督式，只看特徵、不看標籤。為顧及 CPU 效率，
   LOF 與 One-Class SVM 以正常交易的子樣本訓練，Isolation Forest 用全量。
3. 用連續的異常分數計算 ROC-AUC 與 PR-AUC（average precision）；
   極度不平衡下 PR-AUC 比 accuracy / ROC-AUC 更能反映實際偵測效益。
4. 額外報告「flag 前 k 筆最可疑交易」的 precision / recall / F1，
   k 設為 test set 的實際詐欺數，模擬人工可調查的預算上限。
"""
import json
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_curve, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM

from config import OUTPUT_DIR, RANDOM_STATE
from data import load_data
from plotstyle import apply_style

apply_style()

# 子樣本大小：控制 LOF / OCSVM 在 CPU 上的訓練時間
SUBSAMPLE_NORMAL = 20000


def prepare_data():
    df = load_data()
    X = df.drop(columns="Class").values
    y = df["Class"].values
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=RANDOM_STATE)
    scaler = StandardScaler().fit(X_train)
    return (scaler.transform(X_train), scaler.transform(X_test),
            y_train, y_test)


def normal_subsample(X_train, y_train, n):
    """從訓練集的正常樣本抽子集，供 LOF / OCSVM 學習『正常』的樣貌。"""
    normal_idx = np.where(y_train == 0)[0]
    rng = np.random.RandomState(RANDOM_STATE)
    pick = rng.choice(normal_idx, size=min(n, len(normal_idx)), replace=False)
    return X_train[pick]


def anomaly_scores(name, X_train, y_train, X_test):
    """回傳 test set 每筆的異常分數（越大越可疑）與訓練耗時。"""
    t = time.time()
    if name == "Isolation Forest":
        model = IsolationForest(n_estimators=200, contamination="auto",
                                random_state=RANDOM_STATE, n_jobs=-1)
        model.fit(X_train)
        scores = -model.decision_function(X_test)
    elif name == "Local Outlier Factor":
        X_fit = normal_subsample(X_train, y_train, SUBSAMPLE_NORMAL)
        model = LocalOutlierFactor(n_neighbors=20, novelty=True, n_jobs=-1)
        model.fit(X_fit)
        scores = -model.decision_function(X_test)
    elif name == "One-Class SVM":
        X_fit = normal_subsample(X_train, y_train, SUBSAMPLE_NORMAL)
        model = OneClassSVM(kernel="rbf", gamma="scale", nu=0.01)
        model.fit(X_fit)
        scores = -model.decision_function(X_test)
    else:
        raise ValueError(name)
    return scores, time.time() - t


def evaluate(y_test, scores):
    roc = roc_auc_score(y_test, scores)
    ap = average_precision_score(y_test, scores)
    k = int(y_test.sum())  # 調查預算 = 實際詐欺數
    thresh = np.sort(scores)[::-1][k - 1]
    y_pred = (scores >= thresh).astype(int)
    return {
        "ROC_AUC": roc,
        "PR_AUC": ap,
        "Precision@k": precision_score(y_test, y_pred, zero_division=0),
        "Recall@k": recall_score(y_test, y_pred, zero_division=0),
        "F1@k": f1_score(y_test, y_pred, zero_division=0),
    }


def plot_curves(y_test, all_scores):
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for name, scores in all_scores.items():
        fpr, tpr, _ = roc_curve(y_test, scores)
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, scores):.3f})")
        prec, rec, _ = precision_recall_curve(y_test, scores)
        axes[1].plot(rec, prec, label=f"{name} (AP={average_precision_score(y_test, scores):.3f})")
    axes[0].plot([0, 1], [0, 1], "--", color="grey", lw=1)
    axes[0].set(xlabel="偽陽性率 (FPR)", ylabel="真陽性率 (TPR)", title="ROC 曲線")
    axes[0].legend(loc="lower right")
    base = y_test.mean()
    axes[1].axhline(base, ls="--", color="grey", lw=1, label=f"隨機基準={base:.4f}")
    axes[1].set(xlabel="召回率 (Recall)", ylabel="精確率 (Precision)",
                title="Precision-Recall 曲線（不平衡資料關鍵指標）")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "04_roc_pr_curves.png", dpi=130)
    plt.close(fig)


def plot_metric_bars(results):
    df = pd.DataFrame(results).T
    fig, ax = plt.subplots(figsize=(8, 5))
    df[["ROC_AUC", "PR_AUC", "F1@k"]].plot.bar(ax=ax, rot=15,
        color=["#4c72b0", "#c44e52", "#55a868"])
    ax.set_ylabel("分數")
    ax.set_title("三模型指標比較")
    ax.legend(loc="upper right")
    for c in ax.containers:
        ax.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "05_metric_comparison.png", dpi=130)
    plt.close(fig)


def plot_score_distribution(y_test, scores, name):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.hist(scores[y_test == 0], bins=60, density=True, alpha=0.6,
            label="正常", color="#4c72b0")
    ax.hist(scores[y_test == 1], bins=30, density=True, alpha=0.7,
            label="詐欺", color="#c44e52")
    ax.set(xlabel="異常分數（越大越可疑）", ylabel="密度",
           title=f"{name} 異常分數分布")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "06_score_distribution.png", dpi=130)
    plt.close(fig)


def main():
    X_train, X_test, y_train, y_test = prepare_data()
    print(f"訓練集 {X_train.shape}，測試集 {X_test.shape}，"
          f"測試集詐欺數 {int(y_test.sum())}")

    models = ["Isolation Forest", "Local Outlier Factor", "One-Class SVM"]
    all_scores, results = {}, {}
    for name in models:
        scores, elapsed = anomaly_scores(name, X_train, y_train, X_test)
        metrics = evaluate(y_test, scores)
        metrics["fit_seconds"] = round(elapsed, 1)
        all_scores[name] = scores
        results[name] = metrics
        print(f"[{name}] " + "  ".join(
            f"{k}={v:.4f}" if isinstance(v, float) else f"{k}={v}"
            for k, v in metrics.items()))

    plot_curves(y_test, all_scores)
    plot_metric_bars(results)
    best = max(results, key=lambda m: results[m]["PR_AUC"])
    plot_score_distribution(y_test, all_scores[best], best)
    print(f"PR-AUC 最佳模型：{best}")

    with open(OUTPUT_DIR / "results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    pd.DataFrame(results).T.to_csv(OUTPUT_DIR / "results.csv",
                                   encoding="utf-8-sig")
    print("結果已輸出至 output/results.json 與 output/results.csv")


if __name__ == "__main__":
    main()
