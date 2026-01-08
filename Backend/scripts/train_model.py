import pandas as pd
import numpy as np
import pickle
import os
import sys
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
backend_dir = os.path.dirname(current_dir)
sys.path.insert(0, backend_dir)

from fetch_player_data import get_player_data
from build_player_features import build_all_features


def collect_training_data(player_ids: list, season: str = '2024-25', prop_type: str = 'points'):
    all_data = []
    successful = 0
    failed = 0
    
    print(f"\n{'='*60}")
    print(f"COLLECTING TRAINING DATA FOR {prop_type.upper()}")
    print(f"{'='*60}\n")
    
    for i, player_id in enumerate(player_ids, 1):
        print(f"[{i}/{len(player_ids)}] Fetching player ID: {player_id}...", end=' ')
        
        try:
            # Fetch and build features
            df = get_player_data(player_id, season=season)
            
            if df is not None and len(df) >= 10:  # Need at least 10 games
                df_features = build_all_features(df, prop_type=prop_type)
                all_data.append(df_features)
                print(f"✓ {len(df)} games")
                successful += 1
            else:
                print(f"✗ Not enough games")
                failed += 1
                
        except Exception as e:
            print(f"✗ Error: {str(e)[:50]}")
            failed += 1
            continue
    
    print(f"\n{'='*60}")
    print(f"Collection complete: {successful} successful, {failed} failed")
    print(f"{'='*60}\n")
    
    if not all_data:
        print("✗ No data collected! Cannot train model.")
        return None
    
    # Combine all players
    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"✓ Total games collected: {len(combined_df)}")
    
    return combined_df


def prepare_features_and_target(df: pd.DataFrame, prop_type: str = 'points'):
    print(f"\n{'='*60}")
    print(f"PREPARING FEATURES FOR {prop_type.upper()}")
    print(f"{'='*60}\n")
    
    # Define feature columns based on prop type
    base_features = [
        f'avg_{prop_type}_last_5',
        f'avg_{prop_type}_last_10',
        f'std_{prop_type}_last_5',
        f'std_{prop_type}_last_10',
        f'{prop_type}_per_min',
        f'avg_{prop_type}_vs_opp_last_4',
        'avg_minutes_last_5',
        'avg_minutes_last_10',
    ]
    
    # Add prop-specific features
    if prop_type == 'points':
        base_features.extend(['fga_per_min', 'fta_per_min'])
    
    # Filter to only existing columns
    feature_cols = [col for col in base_features if col in df.columns]
    
    print(f"Available features ({len(feature_cols)}):")
    for col in feature_cols:
        print(f"  - {col}")
    
    # Drop rows with NaN in features or target (early games without history)
    df_clean = df[feature_cols + [prop_type]].dropna()
    
    print(f"\nOriginal samples: {len(df)}")
    print(f"After removing NaN: {len(df_clean)}")
    print(f"Dropped: {len(df) - len(df_clean)} samples")
    
    if len(df_clean) < 100:
        print(f"\n✗ WARNING: Only {len(df_clean)} samples. Need at least 100 for good training!")
        print("  Consider adding more players or using more seasons.")
    
    X = df_clean[feature_cols]
    y = df_clean[prop_type]
    
    return X, y, feature_cols


def train_model(X, y, prop_type: str = 'points'):
    print(f"\n{'='*60}")
    print(f"TRAINING MODEL FOR {prop_type.upper()}")
    print(f"{'='*60}\n")
    
    # Split data (80/20 train/test)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, shuffle=True
    )
    
    print(f"Training set: {len(X_train)} games")
    print(f"Test set: {len(X_test)} games\n")
    
    # Train XGBoost model
    print("Training XGBoost regressor...")
    model = xgb.XGBRegressor(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        objective='reg:squarederror',
        verbosity=0
    )
    
    model.fit(X_train, y_train, verbose=False)
    print("✓ Training complete!\n")
    
    # Evaluate
    y_pred_train = model.predict(X_train)
    y_pred_test = model.predict(X_test)
    
    train_mae = mean_absolute_error(y_train, y_pred_train)
    test_mae = mean_absolute_error(y_test, y_pred_test)
    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)
    
    print("="*60)
    print(f"MODEL EVALUATION - {prop_type.upper()}")
    print("="*60)
    print(f"Train MAE:  {train_mae:.2f} {prop_type} | Test MAE:  {test_mae:.2f} {prop_type}")
    print(f"Train RMSE: {train_rmse:.2f} {prop_type} | Test RMSE: {test_rmse:.2f} {prop_type}")
    print(f"Train R²:   {train_r2:.3f}        | Test R²:   {test_r2:.3f}")
    print("="*60)
    
    # Interpretation
    print("\nWhat this means:")
    if test_mae < 3.0:
        print(f"  ✓ EXCELLENT: Model predicts within ~{test_mae:.1f} {prop_type} on average")
    elif test_mae < 5.0:
        print(f"  ✓ GOOD: Model predicts within ~{test_mae:.1f} {prop_type} on average")
    elif test_mae < 7.0:
        print(f"  ⚠ FAIR: Model predicts within ~{test_mae:.1f} {prop_type} on average")
    else:
        print(f"  ✗ POOR: Model predicts within ~{test_mae:.1f} {prop_type} (needs improvement)")
    
    if test_r2 > 0.7:
        print(f"  ✓ Model explains {test_r2*100:.1f}% of variance (STRONG)")
    elif test_r2 > 0.5:
        print(f"  ✓ Model explains {test_r2*100:.1f}% of variance (GOOD)")
    else:
        print(f"  ⚠ Model explains {test_r2*100:.1f}% of variance (MODERATE)")
    
    metrics = {
        'train_mae': float(train_mae),
        'test_mae': float(test_mae),
        'train_rmse': float(train_rmse),
        'test_rmse': float(test_rmse),
        'train_r2': float(train_r2),
        'test_r2': float(test_r2),
        'n_train': len(X_train),
        'n_test': len(X_test)
    }
    
    return model, metrics


def save_model(model, feature_names, prop_type: str = 'points', metrics: dict = None):
    # Create models directory
    current_dir = os.path.dirname(os.path.abspath(__file__))
    backend_dir = os.path.dirname(current_dir)
    models_dir = os.path.join(backend_dir, 'models')
    os.makedirs(models_dir, exist_ok=True)
    
    model_path = os.path.join(models_dir, f'{prop_type}_model.pkl')
    
    model_data = {
        'model': model,
        'feature_names': feature_names,
        'prop_type': prop_type,
        'metrics': metrics
    }
    
    with open(model_path, 'wb') as f:
        pickle.dump(model_data, f)
    
    print(f"\n✓ Model saved to: {model_path}")
    print(f"  - Model type: {prop_type}")
    print(f"  - Features: {len(feature_names)}")
    print(f"  - Test MAE: {metrics['test_mae']:.2f}")


def main():
    print("\n" + "="*60)
    print("NBA PLAYER PROPS - MODEL TRAINING")
    print("="*60)
    
    # Load player IDs from CSV
    script_dir = os.path.dirname(os.path.abspath(__file__))
    csv_path = os.path.join(script_dir, "nba_active_players_2025_26.csv")
    
    try:
        players_df = pd.read_csv(csv_path)
        print(f"✓ Loaded {len(players_df)} players from CSV\n")
    except FileNotFoundError:
        print(f"✗ Could not find CSV at: {csv_path}")
        print("  Make sure nba_active_players_2025_26.csv is in Backend/scripts/")
        return
    
    # Get user input for prop type
    print("Available prop types:")
    print("  1. points")
    print("  2. assists")
    print("  3. rebounds")
    
    prop_type = input("\nWhat stat to train? (points/assists/rebounds): ").lower().strip()
    
    if prop_type not in ['points', 'assists', 'rebounds']:
        print(f"✗ Invalid prop type: '{prop_type}'")
        print("  Must be one of: points, assists, rebounds")
        return
    
    # Ask how many players to use
    default_players = 50
    num_players_input = input(f"\nHow many players to train on? (default: {default_players}): ").strip()
    
    if num_players_input:
        try:
            num_players = int(num_players_input)
        except ValueError:
            print(f"✗ Invalid number, using default: {default_players}")
            num_players = default_players
    else:
        num_players = default_players
    
    # Get player IDs (use active players only)
    if 'is_active' in players_df.columns:
        active_players = players_df[players_df['is_active'] == True]
        player_ids = active_players['id'].astype(str).head(num_players).tolist()
        print(f"✓ Using {len(player_ids)} active players")
    else:
        player_ids = players_df['id'].astype(str).head(num_players).tolist()
        print(f"✓ Using {len(player_ids)} players")
    
    # Collect data
    df = collect_training_data(player_ids, season='2024-25', prop_type=prop_type)
    
    if df is None or len(df) == 0:
        print("\n✗ No data collected. Cannot train model.")
        return
    
    # Prepare features
    X, y, feature_names = prepare_features_and_target(df, prop_type)
    
    if len(X) < 50:
        print(f"\n✗ Only {len(X)} training samples. Need at least 50.")
        print("  Try adding more players or checking your data.")
        return
    
    # Train model
    model, metrics = train_model(X, y, prop_type)
    
    # Save model
    save_model(model, feature_names, prop_type, metrics)
    
    print("\n" + "="*60)
    print("TRAINING COMPLETE!")
    print("="*60)
    print(f"✓ {prop_type.upper()} model trained and saved")
    print(f"✓ Ready to make predictions")
    print("\nNext steps:")
    print("  1. Train other prop types (assists, rebounds)")
    print("  2. Test predictions: python predict_with_explanation.py")
    print("  3. Start API: cd ../api && python app.py")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()