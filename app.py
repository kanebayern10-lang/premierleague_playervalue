import os
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt

from level3 import ScoutInferenceEngine

# Page Configuration
st.set_page_config(
    page_title="AI Scout PL | Player Valuation Analyzer",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-title {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E1E2F;
        margin-bottom: 0.2rem;
    }
    .sub-title {
        font-size: 1.05rem;
        color: #555566;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        background: #F8F9FA;
        border-radius: 8px;
        padding: 16px;
        border-left: 4px solid #38003C;
        box-shadow: 0 1px 3px rgba(0,0,0,0.08);
    }
    .badge-bargain {
        background-color: #E6F4EA;
        color: #137333;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
    .badge-overvalued {
        background-color: #FCE8E6;
        color: #C5221F;
        padding: 4px 10px;
        border-radius: 12px;
        font-weight: 600;
        font-size: 0.85rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_resource
def load_scout_engine():
    """Caches the Level 3 inference engine in memory for rapid interactions."""
    return ScoutInferenceEngine()

# Header
st.markdown("<div class='main-title'>⚽ Premier League AI Scout & Value Analyzer</div>", unsafe_allow_html=True)
st.markdown("<div class='sub-title'>Level 4: Real-time ML Valuation, Market Inefficiencies & Tactical Replacement Engine</div>", unsafe_allow_html=True)

try:
    engine = load_scout_engine()
    df_all = engine.df_evaluated
except Exception as e:
    st.error(f"❌ Error initializing Scout Engine: {e}")
    st.info("Ensure level2.py has been run to generate 'xgb_valuation_model.pkl' and 'model_features.pkl'.")
    st.stop()

# ==================== SIDEBAR FILTERS ====================
st.sidebar.header("🎯 Scout Filters")

# Position Filter
positions = ["All"] + sorted(df_all['position'].dropna().unique().tolist())
selected_pos = st.sidebar.selectbox("Position", positions, index=0)

# Club Filter
clubs = ["All Clubs"] + sorted(df_all['club'].dropna().unique().tolist())
selected_club = st.sidebar.selectbox("Club", clubs, index=0)

# Budget Slider
max_val = float(np.ceil(df_all['actual_market_value'].max()))
price_range = st.sidebar.slider(
    "Market Price Range (€M)",
    min_value=0.0,
    max_value=max_val,
    value=(0.0, max_val),
    step=0.5
)

# Minutes Filter
min_minutes = st.sidebar.slider(
    "Minimum Minutes Played",
    min_value=180,
    max_value=int(df_all['minutes_played'].max()),
    value=360,
    step=90
)

# Player Search
search_query = st.sidebar.text_input("Search Player by Name", "")

# Apply Filters
df_filtered = df_all[
    (df_all['actual_market_value'] >= price_range[0]) &
    (df_all['actual_market_value'] <= price_range[1]) &
    (df_all['minutes_played'] >= min_minutes)
]

if selected_pos != "All":
    df_filtered = df_filtered[df_filtered['position'] == selected_pos]

if selected_club != "All Clubs":
    df_filtered = df_filtered[df_filtered['club'] == selected_club]

if search_query:
    df_filtered = df_filtered[df_filtered['player_name'].str.contains(search_query, case=False, na=False)]

# ==================== KPI CARDS ====================
kpi1, kpi2, kpi3, kpi4 = st.columns(4)
with kpi1:
    st.metric("Total Qualified Players", f"{len(df_filtered)}")
with kpi2:
    bargains_cnt = (df_filtered['valuation_gap'] >= 0.30).sum()
    st.metric("Undervalued Targets Found", f"{bargains_cnt}", delta="Bargain Opportunities")
with kpi3:
    avg_price = df_filtered['actual_market_value'].mean() if not df_filtered.empty else 0
    st.metric("Avg Actual Market Price", f"€{avg_price:.2f}M")
with kpi4:
    avg_fair = df_filtered['predicted_value'].mean() if not df_filtered.empty else 0
    st.metric("Avg AI Fair Value", f"€{avg_fair:.2f}M")

st.markdown("---")

# ==================== MAIN TABS ====================
tab1, tab2, tab3, tab4 = st.tabs([
    "💎 Market Radar & Bargains",
    "🔍 Player Scout Dossier",
    "🔄 Tactical Replacement Finder",
    "📊 Model Pricing Drivers"
])

# ----------------- TAB 1: MARKET RADAR -----------------
with tab1:
    st.subheader("Market Valuation Discrepancies (Actual vs AI Fair Value)")
    st.caption("Points above the 45° line represent players whose on-pitch output exceeds their transfer price (Undervalued / Bargains).")

    if not df_filtered.empty:
        # Interactive Scatter Plot using Altair
        scatter = alt.Chart(df_filtered).mark_circle(size=70, opacity=0.8).encode(
            x=alt.X('actual_market_value:Q', title='Actual Market Value (€M)'),
            y=alt.Y('predicted_value:Q', title='Model Fair Value (€M)'),
            color=alt.Color('scout_verdict:N', scale=alt.Scale(
                domain=[
                    '💎 ELITE BARGAIN (High Priority Target)',
                    '⭐ UNDERVALUED (Strong Value)',
                    '⚖️ FAIR VALUE (Priced Correctly)',
                    '📉 OVERPRICED (Brand Premium)',
                    '⚠️ SEVERELY OVERVALUED (Avoid / Sell)'
                ],
                range=['#0F9D58', '#34A853', '#4285F4', '#FBBC05', '#EA4335']
            ), title='Scout Verdict'),
            tooltip=[
                'player_name:N', 'club:N', 'position:N',
                alt.Tooltip('actual_market_value:Q', format='$.2f', title='Actual (€M)'),
                alt.Tooltip('predicted_value:Q', format='$.2f', title='Fair (€M)'),
                alt.Tooltip('valuation_gap:Q', format='$.2f', title='Valuation Gap (€M)'),
                'roi_index:Q'
            ]
        ).properties(height=450).interactive()

        # Diagonal Reference Line (y = x)
        max_axis = max(df_filtered['actual_market_value'].max(), df_filtered['predicted_value'].max()) + 1.0
        ref_df = pd.DataFrame({'x': [0, max_axis], 'y': [0, max_axis]})
        line = alt.Chart(ref_df).mark_line(color='#888888', strokeDash=[4, 4]).encode(x='x', y='y')

        st.altair_chart(scatter + line, use_container_width=True)

        st.subheader("Filtered Player Valuation Ledger")
        display_cols = [
            'player_name', 'club', 'position', 'actual_market_value',
            'predicted_value', 'valuation_gap', 'roi_index', 'scout_verdict',
            'minutes_played', 'contributions_per_90'
        ]
        present_cols = [c for c in display_cols if c in df_filtered.columns]
        st.dataframe(
            df_filtered[present_cols].sort_values(by='valuation_gap', ascending=False),
            use_container_width=True
        )

        csv = df_filtered.to_csv(index=False).encode('utf-8')
        st.download_button(
            label="📥 Download Filtered Scout Report (CSV)",
            data=csv,
            file_name="filtered_scout_report.csv",
            mime="text/csv"
        )
    else:
        st.warning("No players match the selected filter criteria.")

# ----------------- TAB 2: PLAYER DOSSIER -----------------
with tab2:
    st.subheader("Comprehensive Player Scouting Dossier")

    player_options = sorted(df_filtered['player_name'].unique().tolist()) if not df_filtered.empty else sorted(df_all['player_name'].unique().tolist())
    if player_options:
        selected_player = st.selectbox("Select Player to Inspect", player_options)
        p_row = df_all[df_all['player_name'] == selected_player].iloc[0]

        # Top Player Info
        col_name, col_verdict = st.columns([2, 1])
        with col_name:
            st.markdown(f"### {p_row['player_name']}")
            st.markdown(f"**Club:** {p_row['club']} &nbsp;|&nbsp; **Position:** {p_row['position']} &nbsp;|&nbsp; **Minutes:** {int(p_row['minutes_played']):,} mins")
        with col_verdict:
            st.markdown(f"#### Verdict")
            st.markdown(f"**{p_row['scout_verdict']}**")

        # Metric Cards
        d1, d2, d3, d4 = st.columns(4)
        with d1:
            st.metric("Actual Market Cost", f"€{p_row['actual_market_value']:.2f}M")
        with d2:
            st.metric("AI Fair Value", f"€{p_row['predicted_value']:.2f}M")
        with d3:
            gap = p_row['valuation_gap']
            st.metric("Valuation Gap", f"€{gap:+.2f}M", delta=f"{gap:+.2f}M", delta_color="normal")
        with d4:
            st.metric("ROI Value Index", f"{p_row['roi_index']}%")

        st.markdown("#### Performance Profile (Per-90 Rates)")
        s1, s2, s3, s4, s5, s6 = st.columns(6)
        with s1:
            st.metric("Goals / 90", f"{p_row.get('goals_per_90', 0):.2f}")
        with s2:
            st.metric("xG / 90", f"{p_row.get('expected_goals_per_90', 0):.2f}")
        with s3:
            st.metric("Assists / 90", f"{p_row.get('assists_per_90', 0):.2f}")
        with s4:
            st.metric("xA / 90", f"{p_row.get('expected_assists_per_90', 0):.2f}")
        with s5:
            st.metric("xGI / 90", f"{p_row.get('contributions_per_90', 0):.2f}")
        with s6:
            st.metric("Tackles / 90", f"{p_row.get('tackles_per_90', 0):.2f}")

# ----------------- TAB 3: MONEYBALL REPLACEMENTS -----------------
with tab3:
    st.subheader("Tactical Replacement & Moneyball Recommender")
    st.caption("Find like-for-like performance profiles at a fraction of the transfer price using Cosine Metric Matching.")

    col_target, col_budget, col_n = st.columns([2, 1, 1])
    with col_target:
        all_players_list = sorted(df_all['player_name'].unique().tolist())
        default_idx = all_players_list.index("Bukayo Saka") if "Bukayo Saka" in all_players_list else 0
        target_name = st.selectbox("Player You Want to Replace", all_players_list, index=default_idx)

    with col_budget:
        budget_limit = st.slider("Max Transfer Budget (€M)", 2.0, max_val, 8.0, step=0.5)

    with col_n:
        top_candidates = st.slider("Number of Matches", 1, 5, 3)

    if st.button("🔍 Find Tactical Replacements", use_container_width=True):
        recs = engine.find_similar_players(target_name, budget=budget_limit, top_n=top_candidates)
        if isinstance(recs, pd.DataFrame):
            target_p = df_all[df_all['player_name'] == target_name].iloc[0]
            st.success(f"Top {len(recs)} candidates sharing tactical profile with **{target_name}** ({target_p['club']}, €{target_p['actual_market_value']:.2f}M):")
            st.dataframe(recs, use_container_width=True)
        else:
            st.warning(recs)

# ----------------- TAB 4: PRICING DRIVERS -----------------
with tab4:
    st.subheader("Model Explainability & Valuation Drivers")
    st.write(
        "The XGBoost Regressor learns price valuations from on-pitch metrics. "
        "Here are the top quantitative attributes driving market valuations across the Premier League:"
    )

    try:
        importances = engine.model.feature_importances_
        features = engine.feature_cols
        fi_df = pd.DataFrame({'feature': features, 'importance': importances})
        top_fi = fi_df.sort_values(by='importance', ascending=False).head(10)

        chart = alt.Chart(top_fi).mark_bar(color='#38003C').encode(
            x=alt.X('importance:Q', title='Feature Importance Weight'),
            y=alt.Y('feature:N', sort='-x', title='Statistic Metric'),
            tooltip=['feature', alt.Tooltip('importance:Q', format='.4f')]
        ).properties(height=380)

        st.altair_chart(chart, use_container_width=True)
    except Exception as e:
        st.info("Feature importance display unavailable.")

