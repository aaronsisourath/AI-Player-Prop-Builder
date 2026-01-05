from .base_features import build_base_features

def build_points_features(df):
    df["minutes"] = df["minutes"].replace(0, 1)
    
    df = build_base_features(df, stat_col="points")

    # Points-specific features
    df["fga_per_min"] = df["fga"] / df["minutes"]
    df["fta_per_min"] = df["fta"] / df["minutes"]

    return df