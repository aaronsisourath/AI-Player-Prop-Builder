import pandas as pd
import numpy as np
import pickle
import os
import sys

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


# ------------------------------------------------------------------
# Data Collection (TRAINING ONLY)
# ------------------------------------------------------------------
def collect_training_data(player_ids, seasons, prop_type):
    all_data = []

    print("\n" + "=" * 60)
    print(f"COLLECTING TRAINING DATA | {prop_type.upper()}")
    print(f"SEASONS: {', '.join(seasons)}")
    print("=" * 60 + "\n")

    for season in seasons:
        print(f"\n--- Season {season} ---")

        for i, player_id in enumerate(player_ids, 1):
            print(f"[{i}/{len(player_ids)}] Player {player_id}", end=" ")

            try:
                df = get_player_data(player_id, season=season)

                if df is not None and len(df) >= MIN_GAMES_REQUIRED:
                    features_df = build_all_features(df, prop_type=prop_type)
                    features_df["season"] = season
                    all_data.append(features_df)
                    print(f"✓ {len(df)} games")
                else:
                    print("✗ not enough games")

            except Exception as e:
                print(f"✗ error: {str(e)[:50]}")

    if not all_data:
        print("\n✗ No training data collected.")
        return None

    combined_df = pd.concat(all_data, ignore_index=True)
    print(f"\n✓ Total training samples: {len(combined_df)}\n")

    return combined_df


# ------------------------------------------------------------------
# Feature Preparation (IMPROVED)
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

    # Add stat-specific features
    if prop_type == "points":
        base_features.extend(["fga_per_min", "fta_per_min"])
    elif prop_type == "blocks":
        base_features.extend(["blocks_per_min"])
    elif prop_type == "steals":
        base_features.extend(["steals_per_min"])
    elif prop_type == "turnovers":
        base_features.extend(["turnovers_per_min", "assist_to_turnover"])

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

    # Strategy 1: Fill missing values intelligently instead of dropping
    df_filled = df_with_target.copy()
    
    for col in feature_cols:
        if col in df_filled.columns:
            missing_count = df_filled[col].isna().sum()
            if missing_count > 0:
                # For rolling averages, use the overall player mean as fallback
                # For std, use 0 as fallback (no variance assumed)
                if 'std_' in col:
                    df_filled[col] = df_filled[col].fillna(0)
                elif 'avg_' in col or 'per_min' in col or 'assist_to_turnover' in col:
                    # Use median of non-null values for this feature
                    median_val = df_filled[col].median()
                    df_filled[col] = df_filled[col].fillna(median_val)

    # Now only drop rows if they still have ANY missing features
    df_clean = df_filled[feature_cols + [prop_type]].dropna()

    print(f"\nSamples after filling: {len(df_filled)}")
    print(f"Samples after final clean: {len(df_clean)}")
    print(f"Data retention: {(len(df_clean)/len(df)*100):.1f}%")
    
    # Alert if we're losing too much data
    retention_rate = len(df_clean) / len(df)
    if retention_rate < 0.5:
        print("\n⚠️  WARNING: Losing >50% of data during cleaning!")
        print("Consider adjusting MIN_GAMES_REQUIRED or feature requirements.")

    X = df_clean[feature_cols]
    y = df_clean[prop_type]

    return X, y, feature_cols


# ------------------------------------------------------------------
# Model Training
# ------------------------------------------------------------------
def train_model(X, y, prop_type):
    print("\n" + "=" * 60)
    print(f"TRAINING MODEL | {prop_type.upper()}")
    print("=" * 60 + "\n")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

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
    )

    model.fit(X_train, y_train)

    y_pred_test = model.predict(X_test)

    metrics = {
        "test_mae": mean_absolute_error(y_test, y_pred_test),
        "test_rmse": np.sqrt(mean_squared_error(y_test, y_pred_test)),
        "test_r2": r2_score(y_test, y_pred_test),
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
    print("NBA PLAYER PROPS | MULTI-SEASON TRAINING")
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