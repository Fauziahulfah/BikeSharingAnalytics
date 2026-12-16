import pandas as pd

TARGET = "count"
FEATURE_COLUMNS = [
    "season", "holiday", "workingday", "weather",
    "temp", "atemp", "humidity", "windspeed",
    "year", "month", "day", "hour", "dayofweek"
]

REQUIRED_COLUMNS = [
    "datetime", "season", "holiday", "workingday", "weather",
    "temp", "atemp", "humidity", "windspeed", "count"
]

def prepare_dataset(raw: pd.DataFrame):
    df = raw.copy()
    missing_columns = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_columns:
        raise ValueError(f"Kolom wajib tidak ditemukan: {', '.join(missing_columns)}")

    original_rows = len(df)
    df["datetime"] = pd.to_datetime(df["datetime"], errors="coerce")
    invalid_datetime = int(df["datetime"].isna().sum())
    df = df.dropna(subset=["datetime"])

    numeric_cols = [
        "season", "holiday", "workingday", "weather",
        "temp", "atemp", "humidity", "windspeed", "count"
    ]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    missing_before = int(df[numeric_cols].isna().sum().sum())
    df = df.dropna(subset=numeric_cols)

    duplicates = int(df.duplicated().sum())
    df = df.drop_duplicates()

    invalid_target = int((df["count"] < 0).sum())
    df = df[df["count"] >= 0].copy()

    df["year"] = df["datetime"].dt.year
    df["month"] = df["datetime"].dt.month
    df["day"] = df["datetime"].dt.day
    df["hour"] = df["datetime"].dt.hour
    df["dayofweek"] = df["datetime"].dt.dayofweek

    # Kolom casual dan registered tidak dipakai sebagai fitur karena membentuk target count.
    keep_cols = ["datetime"] + FEATURE_COLUMNS + [TARGET]
    df = df[keep_cols].sort_values("datetime").reset_index(drop=True)

    audit = [
        ["Jumlah baris awal", f"{original_rows:,}"],
        ["Tanggal tidak valid dihapus", f"{invalid_datetime:,}"],
        ["Missing value numerik sebelum pembersihan", f"{missing_before:,}"],
        ["Baris duplikat dihapus", f"{duplicates:,}"],
        ["Target negatif dihapus", f"{invalid_target:,}"],
        ["Jumlah baris akhir", f"{len(df):,}"],
        ["Kolom casual dan registered", "Dikeluarkan untuk mencegah data leakage"],
    ]
    return df, audit
