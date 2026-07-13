# 信用卡詐欺偵測：非監督式異常偵測方法比較

用三種非監督式異常偵測演算法（Isolation Forest、Local Outlier Factor、One-Class SVM）
在極度不平衡的信用卡交易資料上找出詐欺，並示範為何在這類問題上
**ROC-AUC 會給人過度樂觀的錯覺，PR-AUC 才是真正該看的指標**。

## 專案動機

信用卡詐欺是典型的異常偵測情境：

- **標籤極度稀少且昂貴**：詐欺樣本只占 0.173%，真實系統上線初期往往連標籤都沒有，
  無法直接套用監督式分類。
- **非監督式方法的價值**：只學習「正常交易長什麼樣」，再把偏離常態的交易標記為可疑，
  不需要事先蒐集大量詐欺標籤即可運作，適合冷啟動與新型態詐欺。
- **調查資源有限**：風控團隊每天能人工調查的案件數有限，因此模型的排序品質
  （把真正的詐欺排在最前面）比整體 accuracy 重要得多。

本專案刻意採用非監督式路線，與監督式不平衡分類形成對照。

## 資料集

- **來源**：[Credit Card Fraud Detection](https://www.openml.org/d/1597)（OpenML data_id=1597，可匿名下載）
- **規模**：284,807 筆交易，30 個特徵
- **特徵**：`V1`–`V28` 為原始特徵經 PCA 去識別化後的成分；`Amount` 為交易金額；`Class` 為標籤（0=正常, 1=詐欺）
- **不平衡程度**：詐欺僅 492 筆（0.173%）
- **缺失值**：無

`src/data.py` 會自動從 OpenML 下載並快取為 parquet，`data/` 已在 `.gitignore` 排除。

## 方法

| 步驟 | 作法 | 為什麼 |
|---|---|---|
| 切分 | 分層抽樣切 30% 為測試集 | 保持測試集詐欺比例一致；標籤只在評估時使用 |
| 前處理 | `StandardScaler` 標準化 | LOF 與 One-Class SVM 依賴距離/核函數，對尺度敏感 |
| 模型 | Isolation Forest / LOF / One-Class SVM | 涵蓋三種不同異常假設：隨機切分深度、局部密度、邊界包絡 |
| 效率 | LOF 與 OCSVM 只用 2 萬筆正常樣本訓練 | CPU 上控制訓練時間；IF 用全量 |
| 評估 | ROC-AUC、**PR-AUC**、Precision/Recall/F1@k | 不平衡資料下 PR-AUC 最具鑑別力；@k 模擬固定調查預算 |

三個模型皆為**非監督式**——訓練時完全不看 `Class`，標籤僅用於最後評分。

`Precision@k` 的 k 設為測試集實際詐欺數（148 筆），代表「若風控團隊只調查模型評分最高的 148 筆，能抓到幾筆真詐欺」。

## 結果

測試集：85,443 筆交易，其中 148 筆為詐欺。

| 模型 | ROC-AUC | PR-AUC | Precision@k | Recall@k | F1@k | 訓練秒數 |
|---|---|---|---|---|---|---|
| Isolation Forest | 0.947 | 0.178 | 0.284 | 0.284 | 0.284 | 1.4 |
| **Local Outlier Factor** | **0.948** | **0.492** | **0.588** | **0.588** | **0.588** | 4.9 |
| One-Class SVM | 0.937 | 0.251 | 0.318 | 0.318 | 0.318 | 6.0 |

（隨機猜測的 PR-AUC 基準約等於詐欺比例 0.0017）

![ROC 與 PR 曲線](output/04_roc_pr_curves.png)

## 關鍵發現

1. **ROC-AUC 具誤導性**：三個模型 ROC-AUC 都約 0.94–0.95，看起來都「很好」，
   實際偵測能力卻天差地遠。原因是 ROC 的偽陽性率分母是龐大的正常交易數，
   少數詐欺被淹沒，曲線看不出差異。
2. **PR-AUC 才看得出高下**：Local Outlier Factor 的 PR-AUC（0.492）是
   Isolation Forest（0.178）的近 2.8 倍。在極度不平衡問題上，
   Precision-Recall 曲線才反映真實的調查效益。
3. **局部密度假設在此資料勝出**：詐欺交易多半是「相對於鄰近正常交易而言的局部離群點」，
   正好命中 LOF 的假設；Isolation Forest 的全域隨機切分較難捕捉這種局部結構。
4. **在固定調查預算下**：只查最可疑的 148 筆，LOF 能抓回 58.8% 的詐欺，
   而 Isolation Forest 只有 28.4%——同樣人力下，抓回率差一倍。

## 改進方向

- **半監督**：若能取得少量已確認詐欺標籤，用來調參閾值或改用 autoencoder 重建誤差。
- **集成**：結合多個異常分數（如 IF + LOF 排名平均）通常比單一模型穩定。
- **特徵工程**：本資料已 PCA 去識別化，實務上可加入交易頻率、地理、裝置等行為特徵。
- **時間漂移**：詐欺手法會演化，需定期重訓並監控 PR-AUC 是否衰退。
- **成本敏感評估**：以實際的漏判/誤攔成本加權，找出最佳作業閾值。

## 專案結構

```
credit-card-fraud-anomaly-detection/
├── src/
│   ├── config.py       # 路徑與隨機種子
│   ├── data.py         # 下載並快取資料集
│   ├── plotstyle.py    # matplotlib 繁中字型設定
│   ├── eda.py          # 探索性分析圖表
│   └── models.py       # 三模型訓練、評估與結果圖表
├── output/             # 圖表與 results.csv / results.json
├── requirements.txt
└── README.md
```

## 重現步驟

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt
python src/eda.py               # 產生 EDA 圖表
python src/models.py            # 訓練、評估、輸出結果
```

首次執行會自動下載資料集（約 150 MB），全程 CPU 可跑，數分鐘內完成。
