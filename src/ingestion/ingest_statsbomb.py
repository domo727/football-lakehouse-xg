from pathlib import Path
import warnings
import numpy as np
import pandas as pd
from statsbombpy import sb
from statsbombpy.api_client import NoAuthWarning

warnings.filterwarnings("ignore", category=NoAuthWarning)

BRONZE_DIR = Path("data/bronze")
BRONZE_DIR.mkdir(parents=True, exist_ok=True)

TOURNAMENTS = [
    ("World Cup 2018", 43, 3),
    ("World Cup 2022", 43, 106),
    ("UEFA Euro 2024", 55, 282),
]


def extract_freeze_frame_features(row):
    ff = row.get("shot_freeze_frame")
    sx, sy = row.get("x"), row.get("y")
    if not isinstance(ff, list) or pd.isna(sx) or pd.isna(sy):
        return pd.Series([0, 0, np.nan])

    defenders_in_cone = 0
    defenders_within_3m = 0
    gk_dist_to_goal = np.nan

    # Triangle vertices: shooter (sx, sy), left post (120, 36), right post (120, 44)
    x1, y1 = sx, sy
    x2, y2 = 120.0, 36.0
    x3, y3 = 120.0, 44.0
    denom = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)

    for p in ff:
        if p.get("teammate", True):
            continue
        loc = p.get("location")
        if not isinstance(loc, list) or len(loc) < 2:
            continue
        px, py = float(loc[0]), float(loc[1])

        if p.get("position", {}).get("name") == "Goalkeeper":
            gk_dist_to_goal = np.hypot(120.0 - px, 40.0 - py)

        if np.hypot(px - sx, py - sy) <= 3.0:
            defenders_within_3m += 1

        if denom != 0:
            a = ((y2 - y3) * (px - x3) + (x3 - x2) * (py - y3)) / denom
            b = ((y3 - y1) * (px - x3) + (x1 - x3) * (py - y3)) / denom
            c = 1.0 - a - b
            if 0.0 <= a <= 1.0 and 0.0 <= b <= 1.0 and 0.0 <= c <= 1.0:
                defenders_in_cone += 1

    return pd.Series([defenders_in_cone, defenders_within_3m, gk_dist_to_goal])


all_matches = []
all_events = []

for name, comp_id, season_id in TOURNAMENTS:
    print(f"Fetching matches for {name}...")
    matches = sb.matches(competition_id=comp_id, season_id=season_id)
    matches["tournament"] = name
    all_matches.append(matches)

    total = len(matches)
    for idx, match_id in enumerate(matches["match_id"].tolist(), start=1):
        print(f"  [{name} {idx}/{total}] match_id={match_id}")
        events = sb.events(match_id=match_id)
        events["tournament"] = name

        if "location" in events.columns:
            coords = events["location"].apply(
                lambda loc: loc if isinstance(loc, list) and len(loc) >= 2 else [None, None]
            )
            events["x"] = [c[0] for c in coords]
            events["y"] = [c[1] for c in coords]
            events = events.drop(columns=["location"])

        # Compute freeze-frame geometry only on Shot rows for speed
        events["defenders_in_cone"] = 0
        events["defenders_within_3m"] = 0
        events["gk_dist_to_goal"] = np.nan

        shot_mask = events["type"] == "Shot"
        if shot_mask.any() and "shot_freeze_frame" in events.columns:
            ff_cols = events.loc[shot_mask].apply(extract_freeze_frame_features, axis=1)
            events.loc[shot_mask, ["defenders_in_cone", "defenders_within_3m", "gk_dist_to_goal"]] = ff_cols.values

        # Drop nested object/list columns before Parquet export
        drop_nested = [c for c in ["shot_freeze_frame", "tactics", "related_events"] if c in events.columns]
        events = events.drop(columns=drop_nested)
        all_events.append(events)

matches_df = pd.concat(all_matches, ignore_index=True)
matches_df.to_parquet(BRONZE_DIR / "matches.parquet", index=False)

events_df = pd.concat(all_events, ignore_index=True)
events_df.to_parquet(BRONZE_DIR / "events_full.parquet", index=False)
print(f"Done! Saved {len(matches_df)} matches and {len(events_df):,} events to data/bronze/")