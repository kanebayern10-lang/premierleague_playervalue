import os
import joblib
import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, root_mean_squared_error

from level1 import load_and_preprocess_data

def align_and_prepare_features(df):
    """
    Encodes categorical features (position), excludes non-predictive metadata,
    and isolates the target valuation variable.

    Parameters:
        df (pd.DataFrame): Cleaned player dataset from Level 1.

    Returns:
        tuple: (X, y, feature_cols, metadata_df)
    """
    print("⚙️ [Level 2] Aligning features & encoding categorical attributes...")
    df_feat = df.copy()

    # 1. One-Hot Encoding for categorical position
    # Ensures binary columns (position_DEF, position_FWD, position_GK, position_MID)
    if 'position' in df_feat.columns:
        df_feat = pd.get_dummies(df_feat, columns=['position'], prefix='position', dtype=int)

    # Guarantee all standard position dummy columns exist even on small slices
    expected_positions = ['position_DEF', 'position_FWD', 'position_GK', 'position_MID']
    for pos_col in expected_positions:
        if pos_col not in df_feat.columns:
            df_feat[pos_col] = 0

    # 2. Separate Target Label
    if 'actual_market_value' not in df_feat.columns:
        raise ValueError("Missing target column 'actual_market_value' in dataset.")
    y = df_feat['actual_market_value']

    # 3. Exclude non-predictive metadata and identifiers
    metadata_cols = [
        'player_name', 'club', 'team', 'team_name', 'team_title', 'club_name',
        'id', 'player_id', 'team_id', 'extracted_at', 'actual_market_value',
        'news', 'corners_and_indirect_freekicks_text', 'direct_freekicks_text',
        'penalties_text'
    ]
    metadata_df = df_feat[[col for col in ['player_name', 'club', 'actual_market_value'] if col in df_feat.columns]]

    # 4. Filter features down strictly to numeric predictive signals
    candidate_features = [col for col in df_feat.columns if col not in metadata_cols]
    numeric_feature_df = df_feat[candidate_features].select_dtypes(include=[np.number])
    feature_cols = numeric_feature_df.columns.tolist()
    X = numeric_feature_df

    print(f"  -> Extracted {len(feature_cols)} predictive features across {len(X)} samples.")
    return X, y, feature_cols, metadata_df

def train_valuation_model(
    df=None,
    model_path="xgb_valuation_model.pkl",
    features_path="model_features.pkl"
):
    """
    Trains an XGBoost Regressor to predict player transfer values,
    evaluates validation metrics, and persists artifacts using joblib.

    Parameters:
        df (pd.DataFrame, optional): Preprocessed data from Level 1.
        model_path (str): Destination path for the saved model binary.
        features_path (str): Destination path for the saved feature list.

    Returns:
        dict: Training results including model, feature list, and evaluation metrics.
    """
    print("🚀 [Level 2] Starting Valuation Model Training Pipeline...")

    # Load cleaned data from Level 1 if not passed in
    if df is None:
        df = load_and_preprocess_data()

    # Feature alignment & one-hot encoding
    X, y, feature_cols, metadata = align_and_prepare_features(df)

    # 80/20 Train / Validation Split
    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    print(f"  -> Training Set: {len(X_train)} players | Validation Set: {len(X_val)} players")

    # Fit XGBoost Regressor
    model = XGBRegressor(
        n_estimators=120,
        learning_rate=0.06,
        max_depth=4,
        subsample=0.85,
        colsample_bytree=0.85,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Evaluate Model
    train_preds = model.predict(X_train)
    val_preds = model.predict(X_val)

    train_r2 = r2_score(y_train, train_preds)
    val_r2 = r2_score(y_val, val_preds)
    val_mae = mean_absolute_error(y_val, val_preds)
    val_rmse = root_mean_squared_error(y_val, val_preds)

    print("\n📊 --- Valuation Model Performance ---")
    print(f"  • Train R² Score : {train_r2:.4f}")
    print(f"  • Val R² Score   : {val_r2:.4f}")
    print(f"  • Val MAE        : €{val_mae:.2f}M")
    print(f"  • Val RMSE       : €{val_rmse:.2f}M")

    # Top Feature Importances
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1][:6]
    print("\n🔍 --- Top Pricing Drivers (Feature Importances) ---")
    for rank, idx in enumerate(sorted_idx, 1):
        print(f"  {rank}. {feature_cols[idx]:<25} : {importances[idx]:.4f}")

    # Artifact Preservation
    print("\n💾 [Level 2] Persisting model artifacts with joblib...")
    joblib.dump(model, model_path)
    joblib.dump(feature_cols, features_path)
    print(f"  ✓ Model saved to: {model_path}")
    print(f"  ✓ Feature list saved to: {features_path}")

    # Build Sample Prediction Comparison on Validation Set
    val_summary = metadata.loc[X_val.index].copy()
    val_summary['predicted_value'] = np.round(val_preds, 2)
    val_summary['valuation_gap'] = np.round(val_summary['predicted_value'] - val_summary['actual_market_value'], 2)
    val_summary['status'] = np.where(
        val_summary['valuation_gap'] > 0.5, 'Undervalued (Bargain)',
        np.where(val_summary['valuation_gap'] < -0.5, 'Overvalued (Premium)', 'Fairly Priced')
    )

    return {
        "model": model,
        "feature_cols": feature_cols,
        "metrics": {
            "train_r2": train_r2,
            "val_r2": val_r2,
            "val_mae": val_mae,
            "val_rmse": val_rmse
        },
        "val_summary": val_summary
    }

if __name__ == "__main__":
    results = train_valuation_model()
    print("\n--- Level 2 Sample Valuation Output (Validation Set) ---")
    sample_display = results["val_summary"][
        ['player_name', 'club', 'actual_market_value', 'predicted_value', 'valuation_gap', 'status']
    ].head(10)
    print(sample_display.to_string(index=False))

