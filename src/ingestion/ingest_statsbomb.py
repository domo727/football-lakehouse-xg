from pathlib import Path
import pandas as pd
from statsbombpy import sb

BRONZE_DIR = Path("data/bronze")
BRONZE_DIR.mkdir(parents=True, exist_ok=True)

# 2022 FIFA World Cup (competition_id=43, season_id=106)
COMPETITION_ID = 43
SEASON_ID = 106

print("Fetching World Cup 2022 matches from StatsBomb Open Data...")
matches = sb.matches(competition_id=COMPETITION_ID, season_id=SEASON_ID)
matches.to_parquet(BRONZE_DIR / "matches.parquet", index=False)
print(f"Saved {len(matches)} matches to data/bronze/matches.parquet")

# Pull events for the first 5 matches as a fast starter sample
sample_match_ids = matches["match_id"].head(5).tolist()
all_events = []

for match_id in sample_match_ids:
    print(f"Fetching events for match_id={match_id}...")
    events = sb.events(match_id=match_id)
    if "location" in events.columns:
        coords = events["location"].apply(
            lambda loc: loc if isinstance(loc, list) and len(loc) >= 2 else [None, None]
        )
        events["x"] = [c[0] for c in coords]
        events["y"] = [c[1] for c in coords]
        events = events.drop(columns=["location"])
    all_events.append(events)

events_df = pd.concat(all_events, ignore_index=True)
events_df.to_parquet(BRONZE_DIR / "events_sample.parquet", index=False)
print(f"Saved {len(events_df):,} events to data/bronze/events_sample.parquet")