import pandas as pd
import time
from pathlib import Path
from nba_api.stats.endpoints import playergamelogs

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
        league_id_nullable="00"
    )

    frames = game_logs.get_data_frames()

    if not frames:
        raise RuntimeError(f"No dataframes returned for {season}")

    df = frames[0]

    print(f"Retrieved {len(df)} player-game logs from {season}")

    return df

def main():
    all_games = []
    for season in SEASONS:
        try:
            df = collect_season(season)
            all_games.append(df)

                #Avoid API overload
            time.sleep(1.5)

        except Exception as error:
            print(f"Failed to retrieve {season}: {error}")

    if not all_games:
        raise RuntimeError("Data collection failed.")

    combined = pd.concat(all_games, ignore_index=True)

    combined.to_csv(DATA_DIR / "game_log_records.csv", index=False)

    print(f"Retrieved {len(combined)} game-log records.")

if __name__ == "__main__":
    main()