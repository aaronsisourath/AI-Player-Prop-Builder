from nba_api.stats.static import players
import pandas as pd

# Get all players
all_players = players.get_players()

# Filter only active players (2025-26 season)
active_players = [p for p in all_players if p['is_active']]

# Save to CSV for easy reference
df = pd.DataFrame(active_players)
df.to_csv("nba_active_players_2025_26.csv", index=False)

print("Saved player name → ID mapping to nba_active_players_2025_26.csv")
