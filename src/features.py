import pandas as pd
from pathlib import Path

CLEAN_DATA = Path("data/clean/cleaned_data.csv")
PROCESSED_DATA = Path("data/processed/training_data.csv")

PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)

def create_features():

    df = pd.read_csv(CLEAN_DATA)

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    df["OPPONENT"] = df["MATCHUP"].str.extract(r"(?:vs\.|@)\s*([A-Z]{3})")

    df["IS_HOME"] = (df["MATCHUP"].str.contains("vs\\.", regex=True, na=False)).astype(int)

    df["SEASON_KEY"] = df["GAME_DATE"].dt.year.where(
        df["GAME_DATE"].dt.month >=7,
        df["GAME_DATE"].dt.year - 1
    )

    player = df.groupby("PLAYER_ID")

    def prev_five_avg(column):

        return player[column].transform(
            lambda s: s.shift(1).rolling(
                window=5,
                min_periods=1
            ).mean()
        )



if __name__ == "__main__":
    create_features()