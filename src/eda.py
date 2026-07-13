"""探索性資料分析：產生類別分布、金額分布與特徵分離度圖表。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

from config import OUTPUT_DIR
from data import load_data
from plotstyle import apply_style

sns.set_theme(style="whitegrid")
apply_style()


def plot_class_distribution(df):
    counts = df["Class"].value_counts().sort_index()
    fraud_rate = counts[1] / counts.sum()
    fig, ax = plt.subplots(figsize=(6, 4.5))
    bars = ax.bar(["正常 (0)", "詐欺 (1)"], counts.values,
                  color=["#4c72b0", "#c44e52"])
    ax.set_yscale("log")
    ax.set_ylabel("交易筆數（對數刻度）")
    ax.set_title(f"類別分布：詐欺僅占 {fraud_rate:.3%}")
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}",
                ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "01_class_distribution.png", dpi=130)
    plt.close(fig)


def plot_amount_distribution(df):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
    for cls, name, color in [(0, "正常", "#4c72b0"), (1, "詐欺", "#c44e52")]:
        axes[0].hist(np.log1p(df.loc[df.Class == cls, "Amount"]), bins=50,
                     density=True, alpha=0.6, label=name, color=color)
    axes[0].set_xlabel("log(1 + 交易金額)")
    axes[0].set_ylabel("密度")
    axes[0].set_title("交易金額分布（對數轉換）")
    axes[0].legend()

    data = [df.loc[df.Class == 0, "Amount"], df.loc[df.Class == 1, "Amount"]]
    axes[1].boxplot(data, tick_labels=["正常", "詐欺"], showfliers=False)
    axes[1].set_ylabel("交易金額")
    axes[1].set_title("交易金額箱型圖（隱藏極端值）")
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "02_amount_distribution.png", dpi=130)
    plt.close(fig)


def plot_feature_separation(df):
    """挑選與 Class 相關性最高的兩個 V 特徵，繪製散布圖觀察可分離性。"""
    corr = df.corr(numeric_only=True)["Class"].drop("Class").abs()
    top2 = corr.sort_values(ascending=False).head(2).index.tolist()
    normal = df[df.Class == 0].sample(4000, random_state=42)
    fraud = df[df.Class == 1]
    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.scatter(normal[top2[0]], normal[top2[1]], s=8, alpha=0.3,
               label="正常", color="#4c72b0")
    ax.scatter(fraud[top2[0]], fraud[top2[1]], s=14, alpha=0.7,
               label="詐欺", color="#c44e52")
    ax.set_xlabel(top2[0])
    ax.set_ylabel(top2[1])
    ax.set_title(f"最具區辨力的兩特徵：{top2[0]} vs {top2[1]}")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUTPUT_DIR / "03_feature_separation.png", dpi=130)
    plt.close(fig)
    return top2, corr.sort_values(ascending=False)


def main():
    df = load_data()
    print(f"資料形狀：{df.shape}")
    print(f"缺失值總數：{df.isna().sum().sum()}")
    print(df["Class"].value_counts())
    plot_class_distribution(df)
    plot_amount_distribution(df)
    top2, corr = plot_feature_separation(df)
    print(f"與 Class 相關性最高的特徵：\n{corr.head(6)}")
    print("EDA 圖表已輸出至 output/")


if __name__ == "__main__":
    main()
