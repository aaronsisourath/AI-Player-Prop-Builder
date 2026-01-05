from .base_features import build_base_features

def build_rebounds_features(df):
    df["minutes"] = df["minutes"].replace(0, 1)
    
    df = build_base_features(df, stat_col="rebounds")

    # Rebounds-specific features
    df["rebounds_per_min"] = df["rebounds"] / df["minutes"]

    return df