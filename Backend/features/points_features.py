from Backend.features.base_features import build_base_features

def build_points_features(df):
    df["minutes"] = df["minutes"].replace(0, 1)
    
    df = build_base_features(df, stat_col="points")

    # Points-specific usage proxies
    df["fga_per_min"] = df["fga"].replace(0, 1) / df["minutes"].replace(0, 1)
    df["fta_per_min"] = df["fta"].replace(0, 1) / df["minutes"].replace(0, 1)

    return df