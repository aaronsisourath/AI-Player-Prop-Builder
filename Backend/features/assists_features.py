from features.base_features import build_base_features

def build_assists_features(df):
    df = build_base_features(df, stat_col="assists")

    # Assists-specific usage proxies
    df["assists_per_min"] = df["assists"].replace(0, 1) / df["minutes"].replace(0, 1)

    return df