from features.base_features import build_base_features

def build_rebounds_features(df):
    df = build_base_features(df, stat_col="rebounds")

    # Rebounds-specific usage proxies
    df["oreb_per_min"] = df["oreb"] / df["minutes"]
    df["dreb_per_min"] = df["dreb"] / df["minutes"]

    return df