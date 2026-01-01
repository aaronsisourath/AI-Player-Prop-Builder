# test_nba_api.py
from nba_api.stats.endpoints import playergamelog

# Example: LeBron James ID = 2544 (NBA official IDs)
player_id = '2544'
season = '2025-26'

# Pull game log for the season
log = playergamelog.PlayerGameLog(player_id=player_id, season=season)

# Convert to DataFrame
df = log.get_data_frames()[0]

# Show first 5 games
print(df.head())