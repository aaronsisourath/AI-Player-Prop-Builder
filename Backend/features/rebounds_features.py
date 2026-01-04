from Backend.features.base_features import build_base_features

def build_rebounds_features(df):
    df["minutes"] = df["minutes"].replace(0, 1)
    
    df = build_base_features(df, stat_col="rebounds")

    # Rebounds-specific usage proxies
    df["oreb_per_min"] = df["oreb"].replace(0, 1) / df["minutes"].replace(0, 1)
    df["dreb_per_min"] = df["dreb"].replace(0, 1) / df["minutes"].replace(0, 1)

    return df