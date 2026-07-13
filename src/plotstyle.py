"""統一 matplotlib 樣式與繁體中文字型設定。"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

# Windows 內建繁體中文字型，依序尋找可用者
_CJK_CANDIDATES = ["Microsoft JhengHei", "Microsoft YaHei", "PMingLiU", "SimHei"]


def apply_style():
    available = {f.name for f in font_manager.fontManager.ttflist}
    for name in _CJK_CANDIDATES:
        if name in available:
            plt.rcParams["font.sans-serif"] = [name]
            break
    plt.rcParams["axes.unicode_minus"] = False
