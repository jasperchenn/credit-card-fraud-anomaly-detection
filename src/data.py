"""載入信用卡詐欺資料集（OpenML data_id=1597），本地快取後重複使用。"""
import pandas as pd
from sklearn.datasets import fetch_openml

from config import CACHE_DIR, OPENML_DATA_ID

_PARQUET = CACHE_DIR / "creditcard.parquet"


def load_data() -> pd.DataFrame:
    """回傳完整資料表：V1–V28、Amount、Class（0=正常, 1=詐欺）。"""
    if _PARQUET.exists():
        return pd.read_parquet(_PARQUET)

    bunch = fetch_openml(
        data_id=OPENML_DATA_ID, as_frame=True, parser="auto",
        data_home=str(CACHE_DIR),
    )
    df = bunch.frame.copy()
    df["Class"] = df["Class"].astype(int)
    try:
        df.to_parquet(_PARQUET)
    except Exception:
        pass  # 缺 pyarrow 時略過快取，不影響流程
    return df


if __name__ == "__main__":
    df = load_data()
    print(df.shape)
    print(df["Class"].value_counts(normalize=True))
