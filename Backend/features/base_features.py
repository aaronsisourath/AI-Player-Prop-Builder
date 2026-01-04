import pandas as pd

def build_base_features(
    df: pd.DataFrame, 
    stat_col: str,
    player_col: str = 'player_id',
    date_col: str = 'game_date',
    minutes_col: str = 'minutes',
    opponent_col: str = "opponent_team",
    windows=(5,10),
    h2h_window=4,
):
    
    df = df.sort_values([player_col, date_col]).copy()
    
    shifted_stat = df.groupby(player_col)[stat_col].shift(1)
    shifted_min = df.groupby(player_col)[minutes_col].shift(1)
    
    for w in windows:
        df[f"avg_{stat_col}_last_{w}"] = (
            shifted_stat.groupby(df[player_col])
            .rolling(w)
            .mean()
            .reset_index(level=0, drop=True)
        )
        
        df[f"std_{stat_col}_last_{w}"] = (
            shifted_stat.groupby(df[player_col])
            .rolling(w)
            .mean()
            .reset_index(level=0, drop=True)
        )
        
        df[f"avg_minutes_last_{w}"] = (
            shifted_min.groupby(df[player_col])
            .rolling(w)
            .mean()
            .reset_index(level=0, drop=True)
        )
        
    # Efficiency Rate Feature
    df[f"{stat_col}_per_min"] = df[stat_col] / df[minutes_col]
        
    # Head-to-Head Feature
    h2h_shifted = df.groupby([player_col, opponent_col])[stat_col].shift(1)
        
    df[f"avg_{stat_col}_vs_opp_last_{h2h_window}"] = (
        h2h_shifted
        .groupby([df[player_col], df[opponent_col]])
        .rolling(h2h_window)
        .mean()
        .reset_index(level=[0, 1], drop=True)
    )

    return df