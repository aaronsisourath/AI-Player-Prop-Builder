from .base_features import build_base_features

def build_steals_features(df):
    df["minutes"] = df["minutes"].replace(0, 1)
    
    df = build_base_features(df, stat_col="steals")

    # Steals-specific features
    df["steals_per_min"] = df["steals"] / df["minutes"]
    df["steals_per_opp_possession"] = df["steals"] / df.get("opp_possessions", df["minutes"]).replace(0, 1)
    
    return df