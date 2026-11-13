import pandas as pd
import numpy as np
from pathlib import Path

CLEAN_DATA = Path("data/clean/cleaned_data.csv")
PROCESSED_DATA = Path("data/processed/training_data.csv")

PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)

def create_features():

    print("Beginning feature engineering and data processing.")

    df = pd.read_csv(CLEAN_DATA)

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    df["OPPONENT"] = df["MATCHUP"].str.extract(r"(?:vs\.|@)\s*([A-Z]{3})")

    df["IS_HOME"] = (df["MATCHUP"].str.contains("vs\\.", regex=True, na=False)).astype(int)

    df["SEASON_KEY"] = df["GAME_DATE"].dt.year.where(
        df["GAME_DATE"].dt.month >=7,
        df["GAME_DATE"].dt.year - 1
    )

    player = df.groupby("PLAYER_ID")

    #Returns averages of last five games of a specific column
    def prev_ten_avg(column):
        return player[column].transform(
            lambda s: s.shift(1).rolling(
                window=10,
                min_periods=1
            ).mean()
        )

    #Calculate recent averages.
    df["RECENT_PPG"] = prev_ten_avg("PTS")
    df["RECENT_MIN"] = prev_ten_avg("MIN")
    df["RECENT_REB"] = prev_ten_avg("REB")
    df["RECENT_AST"] = prev_ten_avg("AST")
    df["RECENT_FG_PCT"] = prev_ten_avg("FG_PCT")
    df["RECENT_3P_PCT"] = prev_ten_avg("FG3_PCT")
    df["RECENT_FT_PCT"] = prev_ten_avg("FT_PCT")

    df["SEASON_PPG"] = (df.groupby(["PLAYER_ID", "SEASON_KEY"])["PTS"].transform(lambda s: s.shift(1).expanding().mean()))

    df["PREVIOUS_MATCHUP_PTS"] = (df.groupby(["PLAYER_ID", "OPPONENT"])["PTS"].shift(1))

    df["HAS_PREVIOUS_MATCHUP"] = (df["PREVIOUS_MATCHUP_PTS"].notna().astype(int))

    df["REST_DAYS"] = (player["GAME_DATE"].diff().dt.days)

    df["BASELINE_PTS"] = np.where(
        df["PREVIOUS_MATCHUP_PTS"].notna(),
        (df["PREVIOUS_MATCHUP_PTS"] + df["RECENT_PPG"]) / 2,
        df["RECENT_PPG"]
        )

    df["TARGET"] = (df["PTS"] - df["BASELINE_PTS"])

    required_features = [
        "OPPONENT",
        "RECENT_PPG",
        "RECENT_MIN",
        "RECENT_FG_PCT",
        "RECENT_3P_PCT",
        "RECENT_FT_PCT",
        "RECENT_REB",
        "RECENT_AST",
        "SEASON_PPG",
        "REST_DAYS",
        "BASELINE_PTS",
        "TARGET"
    ]

    df.dropna(subset=required_features)

    df.to_csv(PROCESSED_DATA, index=False)

    print("Feature engineering complete!")
    print("Training examples:", len(df))
    print("Unique players:", df["PLAYER_ID"].nunique())
    print("Unique opponents:", df["OPPONENT"].nunique())

    print("\nFeature columns:")
    print(required_features)

    print("\nSample records:")
    print(
        df[
            [
                "PLAYER_NAME",
                "OPPONENT",
                "RECENT_PPG",
                "PREVIOUS_MATCHUP_PTS",
                "BASELINE_PTS",
                "PTS",
                "TARGET"
            ]
        ].head(10)
    )


if __name__ == "__main__":
    create_features()