from .base_features import build_base_features

def build_blocks_features(df):
    df["minutes"] = df["minutes"].replace(0, 1)
    
    df = build_base_features(df, stat_col="blocks")

    # Blocks-specific features
    df["blocks_per_min"] = df["blocks"] / df["minutes"]
    df["blocks_per_fga_against"] = df["blocks"] / df.get("opp_fga", df["minutes"]).replace(0, 1)
    
    return df