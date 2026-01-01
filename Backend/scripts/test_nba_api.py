import pandas as pd
from nba_api.stats.endpoints import playergamelog

# Load your CSV with player names and IDs
# CSV columns: 'full_name', 'id'
players_df = pd.read_csv("nba_active_players_2025_26.csv")

# Ask the user for a player name
player_name = input("Enter the player name (e.g., LeBron James): ")

# Find the player ID
player_row = players_df[players_df['full_name'].str.lower() == player_name.lower()]

if player_row.empty:
    print(f"Player '{player_name}' not found in CSV!")
    exit()
    
player_id = str(player_row.iloc[0]['id'])
print(f"Found player ID: {player_id}")

# Pull game log for the season
season = '2025-26'
log = playergamelog.PlayerGameLog(player_id=player_id, season=season)

# Convert to DataFrame
df = log.get_data_frames()[0]

# Show first 5 games
print(df.head())
