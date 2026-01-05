"""
Script to fetch and preprocess NBA player game log data
"""
import pandas as pd
from nba_api.stats.endpoints import playergamelog
from datetime import datetime

def fetch_player_gamelog(player_id: str, season: str = '2024-25'):
    """
    Fetch game log for a player from NBA API
    
    Args:
        player_id: NBA player ID (as string)
        season: Season in format 'YYYY-YY' (e.g., '2024-25')
    
    Returns:
        DataFrame with game log data
    """
    try:
        log = playergamelog.PlayerGameLog(player_id=player_id, season=season)
        df = log.get_data_frames()[0]
        return df
    except Exception as e:
        print(f"Error fetching data: {e}")
        return None

def preprocess_gamelog(df: pd.DataFrame):
    """
    Preprocess NBA API game log data to match feature builder expectations
    
    Maps NBA API column names to standardized names and cleans data
    """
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
    """
    Extract opponent team abbreviation from matchup string
    Examples: "LAL vs. BOS" -> "BOS", "LAL @ BOS" -> "BOS"
    """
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
    """
    Convert minutes from "MM:SS" format to float
    Example: "35:30" -> 35.5
    """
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
    """
    Main function to fetch and preprocess player data
    
    Args:
        player_id: NBA player ID
        season: Season to fetch
    
    Returns:
        Preprocessed DataFrame ready for feature building
    """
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
    
    # Fetch and preprocess data
    df = get_player_data(player_id, season='2024-25')
    
    if df is not None:
        print("\nFirst 5 games:")
        print(df[['game_date', 'opponent_team', 'minutes', 'points', 'assists', 'rebounds']].head())
        print(f"\nColumns available: {df.columns.tolist()}")