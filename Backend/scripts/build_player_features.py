"""
Script to build features for a player's game log data
"""
import pandas as pd
import sys
import os

# Add parent directory to path to import from features folder
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
sys.path.insert(0, backend_dir)

from features.assists_features import build_assists_features
from features.points_features import build_points_features
from features.rebounds_features import build_rebounds_features

def build_all_features(df: pd.DataFrame, prop_type: str = 'all'):
    """
    Build features for player data based on prop type
    
    Args:
        df: Preprocessed game log DataFrame
        prop_type: 'points', 'assists', 'rebounds', or 'all'
    
    Returns:
        DataFrame with features added
    """
    df = df.copy()
    
    # Replace 0 minutes with 1 to avoid division errors
    df['minutes'] = df['minutes'].replace(0, 1)
    
    if prop_type == 'points' or prop_type == 'all':
        print("Building points features...")
        df = build_points_features(df)
    
    if prop_type == 'assists' or prop_type == 'all':
        print("Building assists features...")
        df = build_assists_features(df)
    
    if prop_type == 'rebounds' or prop_type == 'all':
        print("Building rebounds features...")
        df = build_rebounds_features(df)
    
    return df

def get_latest_features(df: pd.DataFrame, prop_type: str):
    """
    Get the most recent game's features for prediction
    
    Args:
        df: DataFrame with all features built
        prop_type: The stat to focus on
    
    Returns:
        Dictionary with latest features
    """
    if df is None or df.empty:
        return None
    
    # Get the most recent game (last row after sorting by date)
    latest = df.iloc[-1]
    
    # Extract relevant features based on prop type
    feature_dict = {
        'player_id': latest['player_id'],
        'game_date': latest['game_date'],
        'opponent_team': latest['opponent_team'],
        'minutes': latest['minutes'],
    }
    
    # Add stat-specific features
    if prop_type == 'points':
        feature_dict.update({
            'points': latest['points'],
            'avg_points_last_5': latest.get('avg_points_last_5'),
            'avg_points_last_10': latest.get('avg_points_last_10'),
            'std_points_last_5': latest.get('std_points_last_5'),
            'std_points_last_10': latest.get('std_points_last_10'),
            'points_per_min': latest.get('points_per_min'),
            'avg_points_vs_opp_last_4': latest.get('avg_points_vs_opp_last_4'),
        })
    
    elif prop_type == 'assists':
        feature_dict.update({
            'assists': latest['assists'],
            'avg_assists_last_5': latest.get('avg_assists_last_5'),
            'avg_assists_last_10': latest.get('avg_assists_last_10'),
            'std_assists_last_5': latest.get('std_assists_last_5'),
            'std_assists_last_10': latest.get('std_assists_last_10'),
            'assists_per_min': latest.get('assists_per_min'),
            'avg_assists_vs_opp_last_4': latest.get('avg_assists_vs_opp_last_4'),
        })
    
    elif prop_type == 'rebounds':
        feature_dict.update({
            'rebounds': latest['rebounds'],
            'avg_rebounds_last_5': latest.get('avg_rebounds_last_5'),
            'avg_rebounds_last_10': latest.get('avg_rebounds_last_10'),
            'std_rebounds_last_5': latest.get('std_rebounds_last_5'),
            'std_rebounds_last_10': latest.get('std_rebounds_last_10'),
            'rebounds_per_min': latest.get('rebounds_per_min'),
            'avg_rebounds_vs_opp_last_4': latest.get('avg_rebounds_vs_opp_last_4'),
        })
    
    return feature_dict


if __name__ == "__main__":
    # Example usage
    from fetch_player_data import get_player_data
    
    # Test with a player
    player_id = "2544"  # LeBron James as example
    df = get_player_data(player_id, season='2024-25')
    
    if df is not None:
        # Build features
        df_with_features = build_all_features(df, prop_type='points')
        
        # Show latest features
        latest = get_latest_features(df_with_features, 'points')
        
        print("\n=== Latest Game Features ===")
        for key, value in latest.items():
            print(f"{key}: {value}")
        
        # Show dataframe with features
        print("\n=== Recent games with features ===")
        feature_cols = ['game_date', 'opponent_team', 'points', 
                       'avg_points_last_5', 'avg_points_last_10', 'points_per_min']
        print(df_with_features[feature_cols].tail(10))