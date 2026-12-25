import pandas as pd
import time
from pathlib import Path
from nba_api.stats.endpoints import playergamelogs, teamgamelogs

DATA_DIR = Path("data/raw_data")
DATA_DIR.mkdir(parents=True, exist_ok=True)

SEASONS = [
    f"{year}-{str(year+1)[-2:]}"
    for year in range(2010,2026)
]

def collect_season(season):

    print(f"Beginning player-game logs from {season}")
    
    game_logs = playergamelogs.PlayerGameLogs(
        season_nullable=season, 
        season_type_nullable="Regular Season",
        league_id_nullable="00",
    )

    frames = game_logs.get_data_frames()

    if not frames:
        raise RuntimeError(f"No dataframes returned for {season}")

    df = frames[0]

    print(f"Retrieved {len(df)} player-game logs from {season}")

    return df


def collect_advanced_player_logs(season):
    game_logs = playergamelogs.PlayerGameLogs(
        season_nullable=season, 
        season_type_nullable="Regular Season",
        league_id_nullable="00",
        measure_type_player_game_logs_nullable="Advanced"
    )

    frames = game_logs.get_data_frames()

    if not frames:
        raise RuntimeError(f"No dataframes returned for {season}")

    df = frames[0]

    print(f"Retrieved {len(df)} advanced player-game logs from {season}")

    return df

def collect_advanced_team_logs(season):
    team_logs = teamgamelogs.TeamGameLogs(
        season_nullable=season,
        season_type_nullable="Regular Season",
        measure_type_player_game_logs_nullable="Advanced"
    )

    frames = team_logs.get_data_frames()

    if not frames or frames[0].empty:
        raise RuntimeError(f"No team data returned for {season}")

    df = frames[0]

    return df


def main():
    all_games = []
    all_advanced_players = []
    all_advanced_teams = []

    for season in SEASONS:

        try:
            df = collect_season(season)
            all_games.append(df)
        except Exception as error:
            print(f"Failed regular player logs for {season}: {error}")

        time.sleep(1.5)


        try:
            df = collect_advanced_player_logs(season)
            all_advanced_players.append(df)
        except Exception as error:
            print(f"Failed advanced player logs for {season}: {error}")

        time.sleep(1.5)

        try:
            df = collect_advanced_team_logs(season)
            all_advanced_teams.append(df)
        except Exception as error:
            print(f"Failed advanced team logs for {season}: {error}")

        time.sleep(1.5)

    if all_games:
        combined_games = pd.concat(all_games, ignore_index=True)
        combined_games.to_csv(
            DATA_DIR / "game_log_records.csv", index=False
        )
        print(f"Retrieved {len(combined_games)} regular player-game records.")
    else:
        raise RuntimeError("No regular player data was collected.")

    if all_advanced_players:
        combined_advanced_players = pd.concat(
            all_advanced_players, ignore_index=True
        )
        combined_advanced_players.to_csv(
            DATA_DIR / "advanced_player_logs.csv", index=False
        )
        print(
            f"Retrieved {len(combined_advanced_players)} "
            "advanced player-game records."
        )
    else:
        print("WARNING: No advanced player data was collected.")

    if all_advanced_teams:
        combined_advanced_teams = pd.concat(
            all_advanced_teams, ignore_index=True
        )
        combined_advanced_teams.to_csv(
            DATA_DIR / "advanced_team_logs.csv", index=False
        )
        print(
            f"Retrieved {len(combined_advanced_teams)} "
            "advanced team-game records."
        )
    else:
        print("WARNING: No advanced team data was collected.")

    regular_df = pd.concat(all_games, ignore_index=True)
    advanced_df = pd.concat(all_advanced_players, ignore_index=True)

    regular_df.columns = regular_df.columns.str.strip().str.upper()
    advanced_df.columns = advanced_df.columns.str.strip().str.upper()

    advanced_columns = [
        "PLAYER_ID",
        "GAME_ID",
        "USG_PCT",
        "OFF_RATING",
        "TS_PCT"
    ]

    advanced_df = advanced_df[advanced_columns]

    combined = regular_df.merge(
        advanced_df,
        on=["PLAYER_ID", "GAME_ID"],
        how="left"
    )

    combined.to_csv(
        DATA_DIR / "combined_player_logs.csv",
        index=False
    )

if __name__ == "__main__":
    main()