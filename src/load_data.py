import pandas as pd
from config import RAW_CSV, RAW_DIR, UCI_ID, TARGET, BINARY_TARGET


def download_raw() -> pd.DataFrame:
    if RAW_CSV.exists():
        return pd.read_csv(RAW_CSV)
    from ucimlrepo import fetch_ucirepo
    ds = fetch_ucirepo(id=UCI_ID)
    df = ds.data.features.join(ds.data.targets)
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(RAW_CSV, index=False)
    ds.variables.to_csv(RAW_DIR / "uci_variables.csv", index=False)
    return df


def add_binary_target(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df[BINARY_TARGET] = (df[TARGET] == "Dropout").astype(int)
    return df


def first_look(df: pd.DataFrame) -> None:
    print("Shape (rows, cols):", df.shape)
    print("\nColumn types:\n", df.dtypes.value_counts())
    print("\nMissing values (total):", int(df.isna().sum().sum()))
    print("Duplicate rows:", int(df.duplicated().sum()))
    print("\nOriginal 3-class target:\n", df[TARGET].value_counts())
    print("\nBinary target (1 = Dropout):\n",
          df[BINARY_TARGET].value_counts(normalize=True).round(3))
    print("\nColumns:")
    for c in df.columns:
        print(f"  - {c}  (unique values: {df[c].nunique()})")


if __name__ == "__main__":
    data = add_binary_target(download_raw())
    first_look(data)
