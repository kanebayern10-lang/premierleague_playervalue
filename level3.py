import os
import joblib
import pandas as pd
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity

from level1 import load_and_preprocess_data

class ScoutInferenceEngine:
    """
    Level 3: AI Scout Recommendation & Valuation Inference Engine.
    Loads the trained XGBoost model and feature schema to evaluate players,
    identify undervalued market bargains, flag overpriced players,
    and find tactical profile replacements.
    """

    def __init__(
        self,
        model_path="xgb_valuation_model.pkl",
        features_path="model_features.pkl",
        epl_path="data/epl_player_stats.csv",
        fpl_path="data/fpl_data.csv"
    ):
        print("🔍 [Level 3] Initializing AI Scout Inference Engine...")

        # 1. Load artifacts
        if not os.path.exists(model_path) or not os.path.exists(features_path):
            raise FileNotFoundError(
                f"Model artifacts not found ('{model_path}', '{features_path}'). "
                f"Please run level2.py first to train and persist the model."
            )

        self.model = joblib.load(model_path)
        self.feature_cols = joblib.load(features_path)
        print(f"  ✓ Loaded model from: {model_path}")
        print(f"  ✓ Loaded {len(self.feature_cols)} aligned features from: {features_path}")

        # 2. Ingest & evaluate player records
        self.raw_df = load_and_preprocess_data(epl_path=epl_path, fpl_path=fpl_path)
        self.df_evaluated = self.evaluate_players(self.raw_df)
        print(f"✓ [Level 3] Evaluated {len(self.df_evaluated)} player profiles across Premier League.\n")

    def evaluate_players(self, df):
        """
        Runs model inference on any cleaned player dataframe, aligning columns
        to the exact feature schema expected by the trained XGBoost model.
        """
        df_copy = df.copy()

        # One-hot encode position
        if 'position' in df_copy.columns:
            pos_dummies = pd.get_dummies(df_copy['position'], prefix='position', dtype=int)
            df_encoded = pd.concat([df_copy, pos_dummies], axis=1)
        else:
            df_encoded = df_copy

        # Align columns to match the trained model's feature set
        X_aligned = df_encoded.reindex(columns=self.feature_cols, fill_value=0)

        # Predict Fair Market Transfer Value
        predictions = self.model.predict(X_aligned)
        df_copy['predicted_value'] = np.round(predictions, 2)

        # Financial Metrics
        # Valuation Gap: Positive = Bargain (Predicted > Actual), Negative = Overpriced
        df_copy['valuation_gap'] = np.round(df_copy['predicted_value'] - df_copy['actual_market_value'], 2)
        
        # Value Ratio / ROI Index: (Predicted / Actual) * 100
        safe_actual = np.where(df_copy['actual_market_value'] <= 0, 1.0, df_copy['actual_market_value'])
        df_copy['roi_index'] = np.round((df_copy['predicted_value'] / safe_actual) * 100, 1)

        # Scouting Verdict Classification
        def classify_verdict(row):
            gap = row['valuation_gap']
            if gap >= 0.70:
                return '💎 ELITE BARGAIN (High Priority Target)'
            elif gap >= 0.30:
                return '⭐ UNDERVALUED (Strong Value)'
            elif gap <= -0.70:
                return '⚠️ SEVERELY OVERVALUED (Avoid / Sell)'
            elif gap <= -0.30:
                return '📉 OVERPRICED (Brand Premium)'
            else:
                return '⚖️ FAIR VALUE (Priced Correctly)'

        df_copy['scout_verdict'] = df_copy.apply(classify_verdict, axis=1)
        return df_copy

    def get_top_bargains(self, position=None, max_price=None, min_minutes=300, top_n=5):
        """
        Finds the top undervalued transfer targets ranked by highest valuation gap.
        """
        subset = self.df_evaluated[self.df_evaluated['minutes_played'] >= min_minutes]

        if position:
            pos_upper = position.upper()
            subset = subset[subset['position'] == pos_upper]

        if max_price:
            subset = subset[subset['actual_market_value'] <= max_price]

        ranked = subset.sort_values(by='valuation_gap', ascending=False)
        display_cols = [
            'player_name', 'club', 'position', 'actual_market_value',
            'predicted_value', 'valuation_gap', 'roi_index', 'scout_verdict'
        ]
        return ranked[display_cols].head(top_n)

    def get_overvalued_players(self, position=None, top_n=5):
        """
        Finds the most overpriced players where club asking price exceeds on-pitch output.
        """
        subset = self.df_evaluated
        if position:
            subset = subset[subset['position'] == position.upper()]

        ranked = subset.sort_values(by='valuation_gap', ascending=True)
        display_cols = [
            'player_name', 'club', 'position', 'actual_market_value',
            'predicted_value', 'valuation_gap', 'scout_verdict'
        ]
        return ranked[display_cols].head(top_n)

    def find_similar_players(self, target_player_name, budget=None, top_n=3):
        """
        Recommends tactical replacements for a target player using cosine similarity
        on normalized key performance metrics (per-90 stats) within the same position.
        """
        # Search target player
        match = self.df_evaluated[self.df_evaluated['player_name'].str.contains(target_player_name, case=False, na=False)]
        if match.empty:
            return f"❌ Player matching '{target_player_name}' not found."

        target = match.iloc[0]
        pos = target['position']

        # Candidates: same position, minimum minutes, excluding the target player himself
        candidates = self.df_evaluated[
            (self.df_evaluated['position'] == pos) &
            (self.df_evaluated['player_name'] != target['player_name']) &
            (self.df_evaluated['minutes_played'] >= 300)
        ].copy()

        if budget:
            candidates = candidates[candidates['actual_market_value'] <= budget]

        if candidates.empty:
            return f"No suitable candidates found within budget €{budget}M."

        # Metrics used for profile similarity
        sim_metrics = [
            'contributions_per_90', 'goals_per_90', 'assists_per_90',
            'expected_goals_per_90', 'expected_assists_per_90',
            'key_passes_per_90', 'tackles_per_90', 'interceptions_per_90'
        ]
        available_metrics = [m for m in sim_metrics if m in self.df_evaluated.columns]

        target_vec = target[available_metrics].values.reshape(1, -1)
        candidate_matrix = candidates[available_metrics].values

        # Compute Cosine Similarity
        sim_scores = cosine_similarity(target_vec, candidate_matrix)[0]
        candidates['similarity_pct'] = np.round(sim_scores * 100, 1)

        ranked = candidates.sort_values(by=['similarity_pct', 'valuation_gap'], ascending=[False, False])
        display_cols = [
            'player_name', 'club', 'position', 'actual_market_value',
            'predicted_value', 'valuation_gap', 'similarity_pct', 'scout_verdict'
        ]
        return ranked[display_cols].head(top_n)

    def generate_scout_dossier(self, player_name):
        """
        Generates a comprehensive scouting report for an individual player.
        """
        match = self.df_evaluated[self.df_evaluated['player_name'].str.contains(player_name, case=False, na=False)]
        if match.empty:
            return f"❌ Player matching '{player_name}' not found."

        p = match.iloc[0]
        dossier = (
            f"\n╔══════════════════════════════════════════════════════════════════════╗\n"
            f"  SCOUT DOSSIER: {p['player_name'].upper()} ({p['club']} | {p['position']})\n"
            f"╚══════════════════════════════════════════════════════════════════════╝\n"
            f"  • Minutes Played       : {int(p['minutes_played']):,} mins\n"
            f"  • Actual Market Value  : €{p['actual_market_value']:.2f}M\n"
            f"  • AI Fair Value        : €{p['predicted_value']:.2f}M\n"
            f"  • Valuation Gap        : €{p['valuation_gap']:+.2f}M\n"
            f"  • ROI Value Index      : {p['roi_index']}%\n"
            f"  • Scouting Verdict     : {p['scout_verdict']}\n"
            f"  ──────────────────────────────────────────────────────────────────\n"
            f"  Key Performance Metrics (Per 90):\n"
            f"    - Goals / 90         : {p.get('goals_per_90', 0):.2f}\n"
            f"    - Expected Goals /90 : {p.get('expected_goals_per_90', 0):.2f}\n"
            f"    - Assists / 90       : {p.get('assists_per_90', 0):.2f}\n"
            f"    - Expected Assists/90: {p.get('expected_assists_per_90', 0):.2f}\n"
            f"    - Attacking xGI / 90 : {p.get('contributions_per_90', 0):.2f}\n"
            f"    - Tackles / 90       : {p.get('tackles_per_90', 0):.2f}\n"
        )
        return dossier

    def export_report(self, output_path="scouted_players_report.csv"):
        """
        Exports the annotated player database to CSV for Excel / Dashboard consumption.
        """
        self.df_evaluated.to_csv(output_path, index=False)
        print(f"📁 Full scouting report exported to: {output_path}")

if __name__ == "__main__":
    # 1. Initialize Engine
    engine = ScoutInferenceEngine()

    # 2. Executive Overview
    df_eval = engine.df_evaluated
    total_bargains = (df_eval['valuation_gap'] >= 0.30).sum()
    total_overvalued = (df_eval['valuation_gap'] <= -0.30).sum()
    print("📈 ==================== SCOUTING EXECUTIVE SUMMARY ====================")
    print(f"  • Total Players Scouted     : {len(df_eval)}")
    print(f"  • League Average Price      : €{df_eval['actual_market_value'].mean():.2f}M")
    print(f"  • League Average Fair Value : €{df_eval['predicted_value'].mean():.2f}M")
    print(f"  • Undervalued Targets Found : {total_bargains} players")
    print(f"  • Overpriced Players Flagged: {total_overvalued} players\n")

    # 3. Top 5 League-Wide Bargains
    print("💎 ==================== TOP 5 LEAGUE-WIDE BARGAINS ====================")
    top_bargains = engine.get_top_bargains(top_n=5)
    print(top_bargains.to_string(index=False))

    # 4. Position-Specific Bargains (Forwards & Midfielders)
    print("\n⚽ ==================== TOP 3 FORWARD BARGAINS ====================")
    print(engine.get_top_bargains(position='FWD', top_n=3).to_string(index=False))

    print("\n🛡️ ==================== TOP 3 DEFENDER BARGAINS ====================")
    print(engine.get_top_bargains(position='DEF', top_n=3).to_string(index=False))

    # 5. Top 5 Most Overpriced Players
    print("\n⚠️ ==================== TOP 5 OVERPRICED PLAYERS ====================")
    print(engine.get_overvalued_players(top_n=5).to_string(index=False))

    # 6. Profile Replacement Recommendation
    print("\n🔄 ==================== REPLACEMENT SEARCH: BUKAYO SAKA ====================")
    print(engine.find_similar_players(target_player_name="Bukayo Saka", budget=8.0, top_n=3).to_string(index=False))

    # 7. Deep-Dive Dossier
    print(engine.generate_scout_dossier("Declan Rice"))

    # 8. Export to CSV
    engine.export_report("scouted_players_report.csv")

