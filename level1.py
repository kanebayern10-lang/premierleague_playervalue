import os
import glob
import pandas as pd
import numpy as np

def _find_default_path(preferred_paths):
    """Helper to resolve dataset paths across common project directory structures."""
    for path in preferred_paths:
        if path and os.path.exists(path):
            return path
    return None

def load_and_preprocess_data(
    epl_path="data/epl_player_stats.csv",
    fpl_path="data/fpl_data.csv"
):
    """
    Loads raw CSV files, normalizes column names, cleans missing values,
    filters low-minute noise, and computes per-90 performance metrics.

    Parameters:
        epl_path (str): Path to primary EPL player statistics CSV.
        fpl_path (str): Path to optional Fantasy Premier League CSV for valuation.

    Returns:
        pd.DataFrame: Cleaned and feature-engineered player dataset.
    """
    print("⚡ [Level 1] Loading and preprocessing datasets...")

    # 1. Resolve file paths (checks default paths, then checks archive (1) folder)
    resolved_epl_path = _find_default_path([
        epl_path,
        "archive (1)/premier_league_complete_stats_until35thGameDayOnSeason2025-26.csv",
        "archive (1)/premier_league_complete_stats_until31thGameDayOnSeason2025-26.csv",
        "archive (1)/premier_league_complete_stats_whole2025-2026_season.csv",
        *glob.glob("archive (1)/premier_league*.csv"),
        *glob.glob("data/*.csv")
    ])

    resolved_fpl_path = _find_default_path([
        fpl_path,
        "archive (1)/fpl_player_statistics.csv",
        *glob.glob("archive (1)/fpl*.csv"),
        *glob.glob("data/fpl*.csv")
    ])

    if not resolved_epl_path:
        raise FileNotFoundError(
            f"Could not locate EPL dataset. Checked '{epl_path}' and 'archive (1)/' directory."
        )

    print(f"  -> Loading EPL Stats from: {resolved_epl_path}")
    df = pd.read_csv(resolved_epl_path)

    # Standardize column headers to lowercase snake_case
    df.columns = df.columns.str.lower().str.replace(' ', '_').str.replace('-', '_')

    # Comprehensive column mapping across various data sources (Understat, FBref, Sofascore, FPL)
    column_mapping = {
        'name': 'player_name',
        'player': 'player_name',
        'team': 'club',
        'team_title': 'club',
        'team_name': 'club',
        'club_name': 'club',
        'value': 'actual_market_value',
        'market_value': 'actual_market_value',
        'now_cost': 'actual_market_value',
        'min': 'minutes_played',
        'minutes': 'minutes_played',
        'minutesplayed': 'minutes_played',
        'xg': 'expected_goals',
        'expectedgoals': 'expected_goals',
        'xa': 'expected_assists',
        'expectedassists': 'expected_assists',
        'pos': 'position',
        'position_name': 'position',
        'keypasses': 'key_passes',
        'tackleswon': 'tackles_won',
        'cleansheet': 'clean_sheets'
    }
    df = df.rename(columns={k: v for k, v in column_mapping.items() if k in df.columns})

    # Optional: Merge market value / cost from FPL dataset if available
    if resolved_fpl_path and 'actual_market_value' not in df.columns:
        print(f"  -> Merging player valuations from FPL: {resolved_fpl_path}")
        try:
            fpl_df = pd.read_csv(resolved_fpl_path)
            fpl_df.columns = fpl_df.columns.str.lower().str.replace(' ', '_')
            fpl_val_col = 'now_cost' if 'now_cost' in fpl_df.columns else 'value'
            if 'player_name' in fpl_df.columns and fpl_val_col in fpl_df.columns:
                df = df.merge(
                    fpl_df[['player_name', fpl_val_col]].rename(columns={fpl_val_col: 'actual_market_value'}),
                    on='player_name',
                    how='left'
                )
        except Exception as e:
            print(f"  ⚠️ Warning: Could not merge FPL data: {e}")

    # Ensure required baseline columns exist with sensible defaults
    if 'minutes_played' not in df.columns:
        df['minutes_played'] = 900

    if 'actual_market_value' not in df.columns:
        df['actual_market_value'] = 15.0
    else:
        # Impute missing market values with median of existing values
        median_val = df['actual_market_value'].dropna().median()
        df['actual_market_value'] = df['actual_market_value'].fillna(median_val if pd.notna(median_val) else 15.0)
        # Convert raw currency or FPL prices if needed
        if df['actual_market_value'].max() > 1000:
            df['actual_market_value'] = df['actual_market_value'] / 1_000_000.0

    # 2. Filter out low-minute sample noise (minimum 180 minutes / 2 full games)
    df['minutes_played'] = pd.to_numeric(df['minutes_played'], errors='coerce').fillna(0)
    df_clean = df[df['minutes_played'] >= 180].copy()

    # 3. Compute Per-90 Rate Metrics
    metrics_to_normalize = [
        'goals', 'assists', 'expected_goals', 'expected_assists',
        'key_passes', 'tackles', 'interceptions', 'clearances'
    ]
    for m in metrics_to_normalize:
        if m in df_clean.columns:
            df_clean[m] = pd.to_numeric(df_clean[m], errors='coerce').fillna(0)
            df_clean[f'{m}_per_90'] = (df_clean[m] / df_clean['minutes_played']) * 90.0
        else:
            df_clean[f'{m}_per_90'] = 0.0

    # Composite attacking metric: Expected Goal Involvement (xGI) per 90
    df_clean['contributions_per_90'] = (
        df_clean['expected_goals_per_90'] + df_clean['expected_assists_per_90']
    )

    # 4. Handle Age & Position metadata
    if 'age' in df_clean.columns:
        df_clean['age'] = pd.to_numeric(df_clean['age'], errors='coerce').fillna(25)
    else:
        df_clean['age'] = 25
    if 'position' not in df_clean.columns:
        df_clean['position'] = 'MID'
    else:
        # Standardize position codes (e.g. 'M' -> 'MID', 'F' -> 'FWD', 'D' -> 'DEF', 'G' -> 'GK')
        pos_map = {'M': 'MID', 'F': 'FWD', 'D': 'DEF', 'G': 'GK'}
        df_clean['position'] = df_clean['position'].map(lambda p: pos_map.get(str(p).strip().upper(), p))

    # 5. Fill remaining missing numerical values with 0
    numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
    df_clean[numeric_cols] = df_clean[numeric_cols].fillna(0)

    print(f"✓ [Level 1] Finished processing {len(df_clean)} player records.")
    return df_clean

# Guard against running execution code when imported by Level 2 or Level 3
if __name__ == "__main__":
    df_test = load_and_preprocess_data()
    print("\n--- Level 1 Sample Output ---")
    display_cols = [
        col for col in ['player_name', 'club', 'position', 'actual_market_value', 'minutes_played', 'contributions_per_90']
        if col in df_test.columns
    ]
    print(df_test[display_cols].head(10).to_string(index=False))
