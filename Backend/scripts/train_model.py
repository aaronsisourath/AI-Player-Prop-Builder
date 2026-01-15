import pandas as pd
import numpy as np
import pickle
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import xgboost as xgb


# ------------------------------------------------------------------
# Path setup
# ------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BACKEND_DIR = os.path.dirname(SCRIPT_DIR)
sys.path.insert(0, BACKEND_DIR)

from fetch_player_data import get_player_data
from build_player_features import build_all_features


# ------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------
TRAIN_SEASONS = ["2023-24", "2024-25"]
PREDICT_SEASON = "2025-26"
MIN_GAMES_REQUIRED = 10
MAX_WORKERS = 4  # Reduced to avoid rate limiting (was 16)
TIMEOUT_SECONDS = 8  # Increased timeout for slower API responses
MAX_RETRIES = 2  # Retry on server errors
DELAY_BETWEEN_REQUESTS = 0.6  # 600ms delay between requests to avoid rate limiting


# ------------------------------------------------------------------
# Data Collection with Parallel Processing + Fast Failure
# ------------------------------------------------------------------
def fetch_single_player(player_id, season, prop_type):
    """Fetch data for a single player - designed for parallel execution"""
    # Add delay to avoid rate limiting
    time.sleep(DELAY_BETWEEN_REQUESTS)
    
    for attempt in range(MAX_RETRIES + 1):
        try:
            df = get_player_data(player_id, season=season)
            
            if df is not None and len(df) >= MIN_GAMES_REQUIRED:
                features_df = build_all_features(df, prop_type=prop_type)
                features_df["season"] = season
                return features_df, len(df), None
            else:
                return None, 0, "not enough games"
                
        except Exception as e:
            error_msg = str(e)
            
            # If it's a timeout, don't retry - fail fast
            if "timed out" in error_msg.lower() or "timeout" in error_msg.lower():
                return None, 0, "timeout"
            
            # If it's a server error, retry with exponential backoff
            if "500" in error_msg or "internal server error" in error_msg.lower():
                if attempt < MAX_RETRIES:
                    wait_time = (attempt + 1) * 2  # 2s, 4s, 6s...
                    print(f"  Server error, retrying in {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                else:
                    return None, 0, "server error"
            
            # For other errors, retry once more
            if attempt < MAX_RETRIES:
                time.sleep(1)
                continue
            else:
                return None, 0, error_msg[:50]
    
    return None, 0, "max retries exceeded"


def collect_training_data(player_ids, seasons, prop_type):
    all_data = []

    print("\n" + "=" * 60)
    print(f"COLLECTING TRAINING DATA | {prop_type.upper()}")
    print(f"SEASONS: {', '.join(seasons)}")
    print(f"Using {MAX_WORKERS} parallel workers")
    print("=" * 60 + "\n")

    for season in seasons:
        print(f"\n--- Season {season} ---")
        
        # Create list of tasks
        tasks = [(player_id, season, prop_type) for player_id in player_ids]
        
        success_count = 0
        timeout_count = 0
        error_count = 0
        
        # Process in parallel
        with ThreadPoolExecutor(max_workers=MAX_WORKERS) as executor:
            # Submit all tasks
            future_to_player = {
                executor.submit(fetch_single_player, *task): task[0] 
                for task in tasks
            }
            
            # Process results as they complete
            for i, future in enumerate(as_completed(future_to_player), 1):
                player_id = future_to_player[future]
                
                try:
                    features_df, num_games, error = future.result()
                    
                    if features_df is not None:
                        all_data.append(features_df)
                        success_count += 1
                        print(f"[{i}/{len(player_ids)}] Player {player_id} ✓ {num_games} games")
                    else:
                        if error and "timeout" in error.lower():
                            timeout_count += 1
                            print(f"[{i}/{len(player_ids)}] Player {player_id} ✗ TIMEOUT")
                        else:
                            error_count += 1
                            print(f"[{i}/{len(player_ids)}] Player {player_id} ✗ {error}")
                        
                except Exception as e:
                    error_count += 1
                    print(f"[{i}/{len(player_ids)}] Player {player_id} ✗ error: {str(e)[:50]}")
        
        print(f"\n✓ Season {season}: {success_count} success | {timeout_count} timeouts | {error_count} errors")

    if not all_data:
        print("\n✗ No training data collected.")
        return None

    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\n✓ Total training samples: {len(combined_df)}\n")

    return combined_df


# ------------------------------------------------------------------
# Feature Preparation (IMPROVED + Optimized)
# ------------------------------------------------------------------
def prepare_features_and_target(df, prop_type):
    print("\n" + "=" * 60)
    print(f"PREPARING FEATURES | {prop_type.upper()}")
    print("=" * 60 + "\n")

    base_features = [
        f"avg_{prop_type}_last_5",
        f"avg_{prop_type}_last_10",
        f"std_{prop_type}_last_5",
        f"std_{prop_type}_last_10",
        f"{prop_type}_per_min",
        f"avg_{prop_type}_vs_opp_last_4",
        "avg_minutes_last_5",
        "avg_minutes_last_10",
    ]

    # Add stat-specific features (only if they're NOT already in base_features)
    if prop_type == "points":
        base_features.extend(["fga_per_min", "fta_per_min"])
    elif prop_type == "turnovers":
        base_features.extend(["assist_to_turnover"])
    # blocks and steals already have their per_min features from base_features above

    # Only keep features that exist in the dataframe
    feature_cols = [c for c in base_features if c in df.columns]

    print(f"Available features: {len(feature_cols)}/{len(base_features)}")
    print(f"Samples before cleaning: {len(df)}")

    # First, remove rows where target is missing
    df_with_target = df[df[prop_type].notna()].copy()
    print(f"Samples with valid target: {len(df_with_target)}")

    # Check missing values per feature
    print("\nMissing values per feature:")
    for col in feature_cols:
        missing_count = df_with_target[col].isna().sum()
        missing_pct = (missing_count / len(df_with_target)) * 100
        print(f"  {col}: {missing_count} ({missing_pct:.1f}%)")

    # Vectorized filling strategy
    df_filled = df_with_target.copy()
    
    # Compute all medians at once
    medians = df_filled[feature_cols].median()
    
    for col in feature_cols:
        if col in df_filled.columns:
            missing_count = df_filled[col].isna().sum()
            if missing_count > 0:
                if 'std_' in col:
                    df_filled[col].fillna(0, inplace=True)
                elif 'avg_' in col or 'per_min' in col or 'assist_to_turnover' in col:
                    df_filled[col].fillna(medians[col], inplace=True)

    df_clean = df_filled[feature_cols + [prop_type]].dropna()

    print(f"\nSamples after filling: {len(df_filled)}")
    print(f"Samples after final clean: {len(df_clean)}")
    print(f"Data retention: {(len(df_clean)/len(df)*100):.1f}%")
    
    retention_rate = len(df_clean) / len(df)
    if retention_rate < 0.5:
        print("\n⚠️  WARNING: Losing >50% of data during cleaning!")
        print("Consider adjusting MIN_GAMES_REQUIRED or feature requirements.")

    X = df_clean[feature_cols]
    y = df_clean[prop_type]

    return X, y, feature_cols


# ------------------------------------------------------------------
# Model Training (FIXED FOR PANDAS COMPATIBILITY)
# ------------------------------------------------------------------
def train_model(X, y, prop_type):
    print("\n" + "=" * 60)
    print(f"TRAINING MODEL | {prop_type.upper()}")
    print("=" * 60 + "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Convert to numpy arrays to avoid pandas compatibility issues
    X_train_arr = X_train.values if hasattr(X_train, 'values') else X_train
    X_test_arr = X_test.values if hasattr(X_test, 'values') else X_test
    y_train_arr = y_train.values if hasattr(y_train, 'values') else y_train
    y_test_arr = y_test.values if hasattr(y_test, 'values') else y_test

    model = xgb.XGBRegressor(
        n_estimators=150,
        max_depth=6,
        learning_rate=0.08,
        min_child_weight=3,
        subsample=0.8,
        colsample_bytree=0.8,
        objective="reg:squarederror",
        random_state=42,
        verbosity=0,
        n_jobs=-1,  # Use all CPU cores
    )

    model.fit(X_train_arr, y_train_arr)

    y_pred_test = model.predict(X_test_arr)

    metrics = {
        "test_mae": mean_absolute_error(y_test_arr, y_pred_test),
        "test_rmse": np.sqrt(mean_squared_error(y_test_arr, y_pred_test)),
        "test_r2": r2_score(y_test_arr, y_pred_test),
        "samples": len(X),
    }

    print("=" * 60)
    print(f"Test MAE : {metrics['test_mae']:.2f}")
    print(f"Test R²  : {metrics['test_r2']:.3f}")
    print("=" * 60 + "\n")

    return model, metrics


# ------------------------------------------------------------------
# Save Model (for 2025–26 prediction)
# ------------------------------------------------------------------
def save_model(model, feature_names, prop_type, metrics):
    models_dir = os.path.join(BACKEND_DIR, "models")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(
        models_dir, f"{prop_type}_model_for_2025_26.pkl"
    )

    with open(model_path, "wb") as f:
        pickle.dump(
            {
                "model": model,
                "feature_names": feature_names,
                "trained_on_seasons": TRAIN_SEASONS,
                "predict_season": PREDICT_SEASON,
                "metrics": metrics,
            },
            f,
        )

    print(f"✓ Model saved: {model_path}\n")


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------
def main():
    print("\n" + "=" * 60)
    print("NBA PLAYER PROPS | MULTI-SEASON TRAINING (OPTIMIZED)")
    print("TRAIN → 2023–24, 2024–25 | PREDICT → 2025–26")
    print("=" * 60 + "\n")

    csv_path = os.path.join(SCRIPT_DIR, "nba_active_players_2025_26.csv")
    players_df = pd.read_csv(csv_path)

    prop_type = input("Stat to train (points/assists/rebounds/blocks/steals/turnovers): ").strip().lower()
    if prop_type not in {"points", "assists", "rebounds", "blocks", "steals", "turnovers"}:
        print("✗ Invalid prop type")
        return

    num_players = int(input("Number of players (default 75): ") or 75)

    if "is_active" in players_df.columns:
        players_df = players_df[players_df["is_active"] == True]

    player_ids = players_df["id"].astype(str).head(num_players).tolist()

    df = collect_training_data(player_ids, TRAIN_SEASONS, prop_type)
    if df is None:
        return

    X, y, feature_names = prepare_features_and_target(df, prop_type)
    model, metrics = train_model(X, y, prop_type)

    save_model(model, feature_names, prop_type, metrics)

    print("✓ MODEL READY FOR 2025–26 PREDICTIONS\n")


if __name__ == "__main__":
    main()