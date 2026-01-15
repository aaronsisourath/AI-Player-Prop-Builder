from .base_features import build_base_features

def build_turnovers_features(df):
    df["minutes"] = df["minutes"].replace(0, 1)
    
    df = build_base_features(df, stat_col="turnovers")

    # Turnovers-specific features
    df["turnovers_per_min"] = df["turnovers"] / df["minutes"]
    df["assist_to_turnover"] = df["assists"] / df["turnovers"].replace(0, 1)
    df["usage_to_turnover"] = df.get("usage_rate", df["fga"] + df["fta"]) / df["turnovers"].replace(0, 1)
    
    return df