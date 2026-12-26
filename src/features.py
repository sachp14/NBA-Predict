
import pandas as pd
import numpy as np
from pathlib import Path

CLEAN_DATA = Path("data/clean/cleaned_data.csv")
TEAM_DATA = Path("data/raw_data/advanced_team_logs.csv")
PROCESSED_DATA = Path("data/processed/training_data.csv")

PROCESSED_DATA.parent.mkdir(parents=True, exist_ok=True)


def create_features():

    df = pd.read_csv(CLEAN_DATA)
    team_df = pd.read_csv(TEAM_DATA)

    df.columns = df.columns.str.strip().str.upper()
    team_df.columns = team_df.columns.str.strip().str.upper()

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])
    team_df["GAME_DATE"] = pd.to_datetime(team_df["GAME_DATE"])

    player_columns = [
        "PLAYER_ID", "GAME_ID", "GAME_DATE", "TEAM_ID",
        "PLAYER_NAME", "MATCHUP", "PTS", "MIN", "REB",
        "AST", "FG_PCT", "FG3_PCT", "FT_PCT", "USG_PCT"
    ]

    team_columns = [
        "GAME_ID", "GAME_DATE", "TEAM_ID", "DEF_RATING"
    ]

    missing_player = [
        column for column in player_columns
        if column not in df.columns
    ]

    missing_team = [
        column for column in team_columns
        if column not in team_df.columns
    ]

    if missing_team:
        raise ValueError(
            f"Missing team columns: {missing_team}"
        )

    if missing_player:
        raise ValueError(
            f"Missing player columns: {missing_player}"
        )

    df["GAME_ID"] = df["GAME_ID"].astype(str)
    team_df["GAME_ID"] = team_df["GAME_ID"].astype(str)


    df["TEAM_ID"] = df["TEAM_ID"].astype(str)
    team_df["TEAM_ID"] = team_df["TEAM_ID"].astype(str)

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"], errors="coerce")
    team_df["GAME_DATE"] = pd.to_datetime(team_df["GAME_DATE"], errors="coerce")

    player_numeric = [
        "PTS", "MIN", "REB", "AST",
        "FG_PCT", "FG3_PCT", "FT_PCT", "USG_PCT"
    ]

    for column in player_numeric:
        df[column] = pd.to_numeric(
            df[column], errors="coerce"
        )

    team_df["DEF_RATING"] = pd.to_numeric(
        team_df["DEF_RATING"], errors="coerce"
    )

    df = df.sort_values(
        ["PLAYER_ID", "GAME_DATE", "GAME_ID"]
    ).reset_index(drop=True)

    team_df = team_df.sort_values(
        ["TEAM_ID", "GAME_DATE", "GAME_ID"]
    ).reset_index(drop=True)

    df["OPPONENT"] = df["MATCHUP"].str.extract(
        r"(?:vs\.|@)\s*([A-Z]{3})"
    )

    df["IS_HOME"] = (
        df["MATCHUP"].str.contains("vs\\.", regex=True, na=False)
    ).astype(int)

    df["SEASON_KEY"] = df["GAME_DATE"].dt.year.where(
        df["GAME_DATE"].dt.month >= 7,
        df["GAME_DATE"].dt.year - 1
    )

    player = df.groupby("PLAYER_ID")

    def prev_ten_avg(column):
        return player[column].transform(
            lambda s: s.shift(1).rolling(
                window=10,
                min_periods=1
            ).mean()
        )

    df["RECENT_PPG"] = prev_ten_avg("PTS")
    df["RECENT_MIN"] = prev_ten_avg("MIN")
    df["RECENT_REB"] = prev_ten_avg("REB")
    df["RECENT_AST"] = prev_ten_avg("AST")
    df["RECENT_FG_PCT"] = prev_ten_avg("FG_PCT")
    df["RECENT_3P_PCT"] = prev_ten_avg("FG3_PCT")
    df["RECENT_FT_PCT"] = prev_ten_avg("FT_PCT")

    df["SEASON_PPG"] = (
        df.groupby(["PLAYER_ID", "SEASON_KEY"])["PTS"]
        .transform(lambda s: s.shift(1).expanding().mean())
    )

    df["PREVIOUS_MATCHUP_PTS"] = (
        df.groupby(["PLAYER_ID", "OPPONENT"])["PTS"].shift(1)
    )

    df["HAS_PREVIOUS_MATCHUP"] = (
        df["PREVIOUS_MATCHUP_PTS"].notna().astype(int)
    )

    df["REST_DAYS"] = (
        player["GAME_DATE"].diff().dt.days
    )

    df["RECENT_MIN_TREND"] = (
        player["MIN"].transform(
            lambda s: s.shift(1).rolling(
                window=5,
                min_periods=1
            ).mean()
        )
    )


    df["RECENT_USAGE_RATE"] = (
        player["USG_PCT"].transform(
            lambda s: s.shift(1).rolling(
                window=5,
                min_periods=1
            ).mean()
        )
    )


    team_df["SEASON_KEY"] = team_df["GAME_DATE"].dt.year.where(
        team_df["GAME_DATE"].dt.month >= 7,
        team_df["GAME_DATE"].dt.year - 1
    )

    team_df["PRE_GAME_DEF_RATING"] = (
        team_df.groupby(["TEAM_ID", "SEASON_KEY"])["DEF_RATING"]
        .transform(
            lambda s: s.shift(1).expanding().mean()
        )
    )

    team_keys = team_df[["GAME_ID", "TEAM_ID"]].copy()

    print("\nTEAM KEYS")
    print("Rows:", len(team_keys))
    print(
        "Duplicate combinations:",
        team_keys.duplicated(["GAME_ID", "TEAM_ID"]).sum()
    )

    opponents = team_keys.merge(
        team_keys,
        on="GAME_ID",
        suffixes=("_TEAM", "_OPP")
    )

    opponents = opponents[
        opponents["TEAM_ID_TEAM"] != opponents["TEAM_ID_OPP"]
    ].copy()

    opponent_ratings = team_df[
    ["GAME_ID", "TEAM_ID", "PRE_GAME_DEF_RATING"]
    ]

    opponents = opponents.merge(
        opponent_ratings,
        left_on=["GAME_ID", "TEAM_ID_OPP"],
        right_on=["GAME_ID", "TEAM_ID"],
        how="left",
        validate="many_to_one"
    )

    df = df.merge(
        opponents[
            ["GAME_ID", "TEAM_ID_TEAM", "PRE_GAME_DEF_RATING"]
        ],
        left_on=["GAME_ID", "TEAM_ID"],
        right_on=["GAME_ID", "TEAM_ID_TEAM"],
        how="left",
        validate="many_to_one"
    )

    df.rename(
    columns={
        "PRE_GAME_DEF_RATING": "OPPONENT_DEF_RATING"
    },
    inplace=True
    )

    df.drop(columns=["TEAM_ID_TEAM"], inplace=True)

    df["BASELINE_PTS"] = np.where(
        df["PREVIOUS_MATCHUP_PTS"].notna(),
        (
            df["PREVIOUS_MATCHUP_PTS"] + df["RECENT_PPG"]
        ) / 2,
        df["RECENT_PPG"]
    )

    df["TARGET"] = df["PTS"] - df["BASELINE_PTS"]

    required_features = [
        "OPPONENT",
        "IS_HOME",
        "RECENT_PPG",
        "RECENT_MIN",
        "RECENT_REB",
        "RECENT_AST",
        "RECENT_FG_PCT",
        "RECENT_3P_PCT",
        "RECENT_FT_PCT",
        "RECENT_USAGE_RATE",
        "RECENT_MIN_TREND",
        "SEASON_PPG",
        "REST_DAYS",
        "HAS_PREVIOUS_MATCHUP",
        "BASELINE_PTS",
        "OPPONENT_DEF_RATING",
        "TARGET"
    ]


    df = df.dropna(subset=required_features)

    df.to_csv(PROCESSED_DATA, index=False)

    print("\nFeature columns:")
    print(required_features)

    print("\nSample records:")

    print(
        df[
            [
                "PLAYER_NAME",
                "OPPONENT",
                "RECENT_PPG",
                "RECENT_USAGE_RATE",
                "OPPONENT_DEF_RATING",
                "PREVIOUS_MATCHUP_PTS",
                "BASELINE_PTS",
                "PTS",
                "TARGET"
            ]
        ].head(10)
    )


if __name__ == "__main__":
    create_features()
