from features.base_features import build_base_features

def build_points_features(df):
    df = build_base_features(df, stat_col="points")

    # Points-specific usage proxies
    df["fga_per_min"] = df["fga"] / df["minutes"]
    df["fta_per_min"] = df["fta"] / df["minutes"]

    return df