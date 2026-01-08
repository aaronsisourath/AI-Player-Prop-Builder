"""
Test script to verify the entire data pipeline works
Run this from the Backend/scripts/ directory
"""
import pandas as pd
from Backend.scripts.fetch_player_data import get_player_data
from build_player_features import build_all_features, get_latest_features

def test_pipeline():
    """Test the complete pipeline with a known player"""
    
    print("=" * 60)
    print("TESTING NBA PLAYER PROPS PIPELINE")
    print("=" * 60)
    
    # Load player data
    try:
        players_df = pd.read_csv("nba_active_players_2025_26.csv")
        print(f"✓ Loaded {len(players_df)} active players\n")
    except FileNotFoundError:
        print("✗ Could not find nba_active_players_2025_26.csv")
        print("  Make sure the file is in the scripts folder")
        return
    
    # Get player input
    print("Available test players: LeBron James, Stephen Curry, Luka Doncic")
    player_name = input("\nEnter player name to test: ").strip()
    
    # Find player ID
    player_row = players_df[players_df['full_name'].str.lower() == player_name.lower()]
    
    if player_row.empty:
        print(f"✗ Player '{player_name}' not found!")
        print("\nTry one of these instead:")
        print(players_df['full_name'].head(10).tolist())
        return
    
    player_id = str(player_row.iloc[0]['id'])
    print(f"✓ Found {player_name} (ID: {player_id})\n")
    
    # Step 1: Fetch data
    print("-" * 60)
    print("STEP 1: Fetching game log data from NBA API...")
    print("-" * 60)
    
    df = get_player_data(player_id, season='2024-25')
    
    if df is None or df.empty:
        print("✗ Failed to fetch data!")
        return
    
    print(f"✓ Fetched {len(df)} games\n")
    print("Sample of raw data:")
    print(df[['game_date', 'opponent_team', 'minutes', 'points', 'assists', 'rebounds']].head(3))
    print()
    
    # Step 2: Build features
    print("-" * 60)
    print("STEP 2: Building features...")
    print("-" * 60)
    
    # Test with points first
    df_with_features = build_all_features(df, prop_type='points')
    print(f"✓ Features built successfully\n")
    
    # Check what features were created
    feature_cols = [col for col in df_with_features.columns if 'avg_' in col or 'std_' in col or '_per_min' in col]
    print(f"Created {len(feature_cols)} feature columns:")
    print(feature_cols[:10])  # Show first 10
    print()
    
    # Step 3: Get latest features
    print("-" * 60)
    print("STEP 3: Extracting latest game features...")
    print("-" * 60)
    
    latest = get_latest_features(df_with_features, 'points')
    
    if latest:
        print("✓ Latest game features:\n")
        for key, value in latest.items():
            if pd.notna(value):
                print(f"  {key:30s}: {value}")
        print()
    
    # Step 4: Show predictions readiness
    print("-" * 60)
    print("STEP 4: Sample feature data for model")
    print("-" * 60)
    
    # Get last 5 games with key features
    recent_cols = ['game_date', 'opponent_team', 'points', 
                   'avg_points_last_5', 'avg_points_last_10', 
                   'points_per_min', 'avg_points_vs_opp_last_4']
    
    # Filter to only existing columns
    display_cols = [col for col in recent_cols if col in df_with_features.columns]
    
    print("\nLast 5 games with features:")
    print(df_with_features[display_cols].tail(5).to_string(index=False))
    print()
    
    # Summary
    print("=" * 60)
    print("PIPELINE TEST COMPLETE!")
    print("=" * 60)
    print("✓ Data fetching: WORKING")
    print("✓ Feature building: WORKING")
    print("✓ Feature extraction: WORKING")
    print("\nNext steps:")
    print("  1. Train a prediction model with historical data")
    print("  2. Create an API endpoint for predictions")
    print("  3. Build frontend to display predictions")
    print("=" * 60)


if __name__ == "__main__":
    test_pipeline()