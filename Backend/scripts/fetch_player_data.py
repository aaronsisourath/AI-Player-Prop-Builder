import pandas as pd
from nba_api.stats.endpoints import playergamelog, commonplayerinfo
from datetime import datetime

# Global timeout setting
API_TIMEOUT = 5  # Adjust this value (3-10 seconds)

def fetch_player_info(player_id: str):
    """Fetch player's current team and position"""
    try:
        player_info = commonplayerinfo.CommonPlayerInfo(
            player_id=player_id,
            timeout=API_TIMEOUT  # Added timeout
        )
        df = player_info.get_data_frames()[0]
        
        if df.empty:
            return None, None
        
        team_abbr = df['TEAM_ABBREVIATION'].iloc[0] if 'TEAM_ABBREVIATION' in df.columns else None
        position = df['POSITION'].iloc[0] if 'POSITION' in df.columns else None
        
        return team_abbr, position
    except Exception as e:
        print(f"Error fetching player info: {e}")
        return None, None

def fetch_player_gamelog(player_id: str, season: str = '2024-25'):
    try:
        log = playergamelog.PlayerGameLog(
            player_id=player_id, 
            season=season,
            timeout=API_TIMEOUT  # Added timeout
        )
        df = log.get_data_frames()[0]
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

def preprocess_gamelog(df: pd.DataFrame):
    if df is None or df.empty:
        return None
    
    # Create a copy to avoid modifying original
    df = df.copy()
    
    # Map NBA API columns to our expected column names
    column_mapping = {
        'Player_ID': 'player_id',
        'GAME_DATE': 'game_date',
        'MATCHUP': 'matchup',
        'MIN': 'minutes',
        'PTS': 'points',
        'AST': 'assists',
        'REB': 'rebounds',
        'STL': 'steals',
        'BLK': 'blocks',
        'TOV': 'turnovers',
        'FGM': 'fgm',
        'FGA': 'fga',
        'FG3M': 'fg3m',
        'FG3A': 'fg3a',
        'FTM': 'ftm',
        'FTA': 'fta',
        'PLUS_MINUS': 'plus_minus'
    }
    
    # Rename columns
    df = df.rename(columns=column_mapping)
    
    # Convert game_date to datetime
    df['game_date'] = pd.to_datetime(df['game_date'])
    
    # Extract opponent team from matchup (e.g., "LAL vs. BOS" -> "BOS")
    df['opponent_team'] = df['matchup'].apply(extract_opponent)
    
    # Convert minutes from "MM:SS" string to float (total minutes)
    df['minutes'] = df['minutes'].apply(convert_minutes_to_float)
    
    # Fill any NaN values with 0 for stats
    stat_cols = ['points', 'assists', 'rebounds', 'steals', 'blocks', 
                 'turnovers', 'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta']
    for col in stat_cols:
        if col in df.columns:
            df[col] = df[col].fillna(0)
    
    # Sort by date (oldest first) for proper rolling calculations
    df = df.sort_values('game_date').reset_index(drop=True)
    
    return df

def extract_opponent(matchup_str: str):
    if pd.isna(matchup_str):
        return None
    
    # Split by 'vs.' or '@'
    if 'vs.' in matchup_str:
        return matchup_str.split('vs.')[1].strip()
    elif '@' in matchup_str:
        return matchup_str.split('@')[1].strip()
    else:
        return None

def convert_minutes_to_float(minutes_str):
    if pd.isna(minutes_str) or minutes_str == '' or minutes_str == 0:
        return 0.0
    
    try:
        # If already a number, return it
        if isinstance(minutes_str, (int, float)):
            return float(minutes_str)
        
        # Parse "MM:SS" format
        parts = str(minutes_str).split(':')
        if len(parts) == 2:
            mins = int(parts[0])
            secs = int(parts[1])
            return mins + (secs / 60.0)
        else:
            return float(minutes_str)
    except:
        return 0.0

def get_player_data(player_id: str, season: str = '2024-25'):
    print(f"Fetching data for player {player_id}, season {season}...")
    raw_df = fetch_player_gamelog(player_id, season)
    
    if raw_df is None or raw_df.empty:
        print("No data found!")
        return None
    
    print(f"Found {len(raw_df)} games. Preprocessing...")
    processed_df = preprocess_gamelog(raw_df)
    
    print("Data preprocessing complete!")
    return processed_df


if __name__ == "__main__":
    # Test the function
    import os
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "nba_active_players_2025_26.csv")
    players_df = pd.read_csv(csv_path)
    player_name = input("Enter player name: ")
    
    player_row = players_df[players_df['full_name'].str.lower() == player_name.lower()]
    
    if player_row.empty:
        print(f"Player '{player_name}' not found!")
        exit()
    
    player_id = str(player_row.iloc[0]['id'])
    print(f"Found player ID: {player_id}")
    
    # Fetch player info
    team, position = fetch_player_info(player_id)
    print(f"\nPlayer Info:")
    print(f"  Team: {team}")
    print(f"  Position: {position}")
    
    # Fetch and preprocess data
    df = get_player_data(player_id, season='2024-25')
    
    if df is not None:
        print("\nFirst 5 games:")
        print(df[['game_date', 'opponent_team', 'minutes', 'points', 'assists', 'rebounds']].head())
        print(f"\nColumns available: {df.columns.tolist()}")