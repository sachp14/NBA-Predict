import pandas as pd
import numpy as np
from pathlib import Path

RAW_DATA = Path("data/raw_data/game_log_records.csv")
OUTPUT_FILE = Path("data/clean/cleaned_data.csv")

OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

def convert_minutes(value):
    if pd.isna(value):
        return np.nan

    value = str(value)

    if ":" in value:
        minutes, seconds = value.split(":")
        return float(minutes) + float(seconds) / 60

    return float(value)

def clean_data():

    df = pd.read_csv(RAW_DATA)

    print("Original record length: ", len(df))

    df.columns = df.columns.str.strip().str.upper()

    print(df.columns.tolist())

    df["GAME_DATE"] = pd.to_datetime(
        df["GAME_DATE"],
        errors="coerce"
    )

    for column in ["PLAYER_ID", "TEAM_ID"]:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    numeric_stats = [
        "PTS", "REB", "AST", "STL", "BLK", "TOV",
        "FGM", "FGA", "FG_PCT",
        "FG3M", "FG3A", "FG3_PCT",
        "FTM", "FTA", "FT_PCT",
        "USG_PCT", "OFF_RATING", "DEF_RATING",
        "TS_PCT", "PACE"
    ]

    for clmn in numeric_stats:
        if clmn in df.columns:
            df[clmn] = pd.to_numeric(df[clmn], errors="coerce")

    df["MIN"] = df["MIN"].apply(convert_minutes)

    df = df.dropna(subset=[
        "PLAYER_ID",
        "GAME_ID",
        "GAME_DATE",
        "TEAM_ID",
        "MIN"
    ])

    df = df.drop_duplicates(subset=["PLAYER_ID", "GAME_ID"])

    df = df.sort_values(["PLAYER_ID", "GAME_DATE"]).reset_index(drop=True)

    df.to_csv(OUTPUT_FILE, index=False)

    print("Removed faulty records: ", len(pd.read_csv(RAW_DATA)) - len(df))

    print("Saved to: ", OUTPUT_FILE)


if __name__ == "__main__":
    clean_data()


