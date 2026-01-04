from Backend.features.base_features import build_base_features

def build_assists_features(df):
    df["minutes"] = df["minutes"].replace(0, 1)
    
    df = build_base_features(df, stat_col="assists")

    # Assists-specific usage proxies
    df["assists_per_min"] = df["assists"]/ df["minutes"]

    return df