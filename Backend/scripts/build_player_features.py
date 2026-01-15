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
from features.blocks_features import build_blocks_features
from features.steals_features import build_steals_features
from features.turnovers_features import build_turnovers_features


VALID_PROP_TYPES = ['points', 'assists', 'rebounds', 'blocks', 'steals', 'turnovers', 'all']


def build_all_features(df: pd.DataFrame, prop_type: str = 'all'):
    """
    Build features for a specific prop type or all prop types.
    
    Args:
        df: DataFrame with player game logs
        prop_type: One of 'points', 'assists', 'rebounds', 'blocks', 'steals', 'turnovers', or 'all'
    
    Returns:
        DataFrame with added features
    """
    # Validate prop_type
    if prop_type not in VALID_PROP_TYPES:
        raise ValueError(f"prop_type must be one of: {', '.join(VALID_PROP_TYPES)}")
    
    df = df.copy()
    
    # Replace 0 minutes with 1 to avoid division errors
    df['minutes'] = df['minutes'].replace(0, 1)
    
    # Build features based on prop_type
    if prop_type == 'points' or prop_type == 'all':
        print("Building points features...")
        df = build_points_features(df)
    
    if prop_type == 'assists' or prop_type == 'all':
        print("Building assists features...")
        df = build_assists_features(df)
    
    if prop_type == 'rebounds' or prop_type == 'all':
        print("Building rebounds features...")
        df = build_rebounds_features(df)
    
    if prop_type == 'blocks' or prop_type == 'all':
        print("Building blocks features...")
        df = build_blocks_features(df)
    
    if prop_type == 'steals' or prop_type == 'all':
        print("Building steals features...")
        df = build_steals_features(df)
    
    if prop_type == 'turnovers' or prop_type == 'all':
        print("Building turnovers features...")
        df = build_turnovers_features(df)
    
    return df


def get_latest_features(df: pd.DataFrame, prop_type: str):
    """
    Extract the latest game features for a specific prop type.
    
    Args:
        df: DataFrame with features already built
        prop_type: One of 'points', 'assists', 'rebounds', 'blocks', 'steals', 'turnovers'
    
    Returns:
        Dictionary with latest game features
    """
    if df is None or df.empty:
        return None
    
    # Validate prop_type
    valid_types = [pt for pt in VALID_PROP_TYPES if pt != 'all']
    if prop_type not in valid_types:
        raise ValueError(f"prop_type must be one of: {', '.join(valid_types)}")
    
    # Get the most recent game (last row after sorting by date)
    latest = df.iloc[-1]
    
    # Base features for all prop types
    feature_dict = {
        'player_id': latest['player_id'],
        'game_date': latest['game_date'],
        'opponent_team': latest['opponent_team'],
        'minutes': latest['minutes'],
    }
    
    # Add stat-specific features
    stat_features = {
        prop_type: latest[prop_type],
        f'avg_{prop_type}_last_5': latest.get(f'avg_{prop_type}_last_5'),
        f'avg_{prop_type}_last_10': latest.get(f'avg_{prop_type}_last_10'),
        f'std_{prop_type}_last_5': latest.get(f'std_{prop_type}_last_5'),
        f'std_{prop_type}_last_10': latest.get(f'std_{prop_type}_last_10'),
        f'{prop_type}_per_min': latest.get(f'{prop_type}_per_min'),
        f'avg_{prop_type}_vs_opp_last_4': latest.get(f'avg_{prop_type}_vs_opp_last_4'),
    }
    
    # Add prop-specific additional features
    if prop_type == 'points':
        stat_features.update({
            'fga_per_min': latest.get('fga_per_min'),
            'fta_per_min': latest.get('fta_per_min'),
        })
    elif prop_type == 'turnovers':
        stat_features.update({
            'assist_to_turnover': latest.get('assist_to_turnover'),
        })
    
    feature_dict.update(stat_features)
    
    return feature_dict


if __name__ == "__main__":
    # Example usage
    from Backend.scripts.fetch_player_data import get_player_data
    
    # Test with a player
    player_id = "2544"  # LeBron James as example
    df = get_player_data(player_id, season='2024-25')
    
    if df is not None:
        # Test different prop types
        for prop_type in ['points', 'assists', 'blocks']:
            print(f"\n{'='*60}")
            print(f"Testing {prop_type.upper()} features")
            print('='*60)
            
            # Build features
            df_with_features = build_all_features(df, prop_type=prop_type)
            
            # Show latest features
            latest = get_latest_features(df_with_features, prop_type)
            
            print("\n=== Latest Game Features ===")
            for key, value in latest.items():
                print(f"{key}: {value}")
            
            # Show dataframe with features
            print(f"\n=== Recent games with {prop_type} features ===")
            feature_cols = ['game_date', 'opponent_team', prop_type, 
                           f'avg_{prop_type}_last_5', f'avg_{prop_type}_last_10', 
                           f'{prop_type}_per_min']
            # Only show columns that exist
            existing_cols = [col for col in feature_cols if col in df_with_features.columns]
            print(df_with_features[existing_cols].tail(5))