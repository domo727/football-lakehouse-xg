from pathlib import Path
import duckdb
import joblib
import matplotlib.pyplot as plt
from mplsoccer import Pitch
import numpy as np
import pandas as pd
import plotly.express as px
from scipy.ndimage import gaussian_filter
import streamlit as st

st.set_page_config(
    page_title="Football xG Data Lakehouse",
    page_icon="⚽",
    layout="wide",
)

DB_PATH = Path("data/lakehouse.duckdb")
MODEL_PATH = Path("models/xg_model.joblib")


@st.cache_data
def load_tables():
    con = duckdb.connect(str(DB_PATH), read_only=True)
    leaderboard = con.sql("SELECT * FROM main.mart_player_xg").df()
    shots = con.sql("SELECT * FROM main.ml_shot_predictions").df()
    touches = con.sql("SELECT * FROM main.stg_player_touches").df()
    con.close()
    return leaderboard, shots, touches


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


st.title("⚽ Football xG Analytics Lakehouse")
st.caption(
    "Medallion Architecture (Bronze Parquet → Silver/Gold dbt + DuckDB → Scikit-Learn xG Model) "
    "| World Cup 2018, World Cup 2022 & UEFA Euro 2024"
)

if not DB_PATH.exists():
    st.error(f"Database not found at `{DB_PATH}`. Run `dbt run` and `python src/ml/train_xg.py` first.")
    st.stop()

leaderboard_df, shots_df, touches_df = load_tables()

# Sidebar Tournament Filter
tournaments = ["All Tournaments"] + sorted(leaderboard_df["tournament"].dropna().unique().tolist())
selected_tournament = st.sidebar.selectbox("Select Tournament", tournaments)

if selected_tournament != "All Tournaments":
    lb_filtered = leaderboard_df[leaderboard_df["tournament"] == selected_tournament].copy()
    shots_filtered = shots_df[shots_df["tournament"] == selected_tournament].copy()
    touches_filtered = touches_df[touches_df["tournament"] == selected_tournament].copy()
else:
    lb_filtered = (
        leaderboard_df.groupby(["player", "team"], as_index=False)
        .agg(
            total_shots=("total_shots", "sum"),
            goals=("goals", "sum"),
            total_xg=("total_xg", "sum"),
            xg_overperformance=("xg_overperformance", "sum"),
            avg_shot_distance=("avg_shot_distance", "mean"),
        )
        .sort_values(by=["total_xg", "total_shots"], ascending=False)
    )
    shots_filtered = shots_df.copy()
    touches_filtered = touches_df.copy()

# Top KPI Row
c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Shots Analyzed", f"{len(shots_filtered):,}")
c2.metric("Total Goals", f"{int(shots_filtered['is_goal'].sum()):,}")
c3.metric("Custom Model Total xG", f"{shots_filtered['model_xg'].sum():.1f}")
c4.metric("StatsBomb Benchmark xG", f"{shots_filtered['statsbomb_xg'].sum():.1f}")

tab1, tab2, tab3 = st.tabs([
    "🏆 Tournament xG Leaderboard",
    "🔥 Player Heatmap & Shot Map",
    "🎯 Live xG Shot Simulator",
])

# --- TAB 1: LEADERBOARD ---
with tab1:
    st.subheader(f"Top Finishers — {selected_tournament}")
    min_shots = st.slider("Minimum Shots", min_value=1, max_value=25, value=5)
    lb_display = lb_filtered[lb_filtered["total_shots"] >= min_shots].reset_index(drop=True)

    col_table, col_chart = st.columns([1.2, 1])
    with col_table:
        st.dataframe(
            lb_display.style.format(
                {
                    "goals": "{:.0f}",
                    "total_xg": "{:.2f}",
                    "xg_overperformance": "{:+.2f}",
                    "avg_shot_distance": "{:.1f}m",
                }
            ),
            use_container_width=True,
            height=460,
        )

    with col_chart:
        fig_scatter = px.scatter(
            lb_display.head(40),
            x="total_xg",
            y="goals",
            size="total_shots",
            color="xg_overperformance",
            color_continuous_scale="RdYlGn",
            hover_name="player",
            hover_data=["team", "total_shots"],
            title="Expected Goals (xG) vs. Actual Goals (Top 40 Players)",
            labels={"total_xg": "Expected Goals (xG)", "goals": "Actual Goals"},
        )
        max_val = max(lb_display["total_xg"].max(), lb_display["goals"].max()) + 1
        fig_scatter.add_shape(
            type="line", x0=0, y0=0, x1=max_val, y1=max_val,
            line=dict(color="gray", dash="dash"),
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

# --- TAB 2: HEATMAP & SHOT MAP ---
with tab2:
    st.subheader("Player Touch Heatmap & Shot Map")
    teams = sorted(touches_filtered["team"].dropna().unique().tolist())
    default_team_idx = teams.index("Argentina") if "Argentina" in teams else 0
    selected_team = st.selectbox("Select Team", teams, index=default_team_idx)

    team_players = sorted(
        touches_filtered[touches_filtered["team"] == selected_team]["player"].dropna().unique().tolist()
    )
    default_player_idx = (
        team_players.index("Lionel Andrés Messi Cuccittini")
        if "Lionel Andrés Messi Cuccittini" in team_players
        else 0
    )
    selected_player = st.selectbox("Select Player", team_players, index=default_player_idx)

    p_touches = touches_filtered[
        (touches_filtered["team"] == selected_team) & (touches_filtered["player"] == selected_player)
    ]
    p_shots = shots_filtered[
        (shots_filtered["team"] == selected_team) & (shots_filtered["player"] == selected_player)
    ]

    col_hm, col_sm = st.columns(2)

    with col_hm:
        st.markdown(f"**Action Heatmap ({len(p_touches):,} touches/passes/carries)**")
        pitch = Pitch(pitch_type="statsbomb", line_zorder=2, pitch_color="#1e293b", line_color="#e2e8f0")
        fig_hm, ax_hm = pitch.draw(figsize=(7, 5))
        fig_hm.set_facecolor("#1e293b")
        if len(p_touches) > 5:
            bin_stat = pitch.bin_statistic(p_touches["x"], p_touches["y"], statistic="count", bins=(25, 25))
            bin_stat["statistic"] = gaussian_filter(bin_stat["statistic"], 1)
            pitch.heatmap(bin_stat, ax=ax_hm, cmap="hot", edgecolors="#1e293b")
        st.pyplot(fig_hm)
        plt.close(fig_hm)

    with col_sm:
        st.markdown(f"**Shot Map ({len(p_shots)} shots | Model xG: {p_shots['model_xg'].sum():.2f})**")
        half_pitch = Pitch(
            pitch_type="statsbomb", half=True, line_zorder=2, pitch_color="#1e293b", line_color="#e2e8f0"
        )
        fig_sm, ax_sm = half_pitch.draw(figsize=(7, 5))
        fig_sm.set_facecolor("#1e293b")
        goals_df = p_shots[p_shots["is_goal"] == 1]
        misses_df = p_shots[p_shots["is_goal"] == 0]

        if not misses_df.empty:
            half_pitch.scatter(
                misses_df["shot_x"], misses_df["shot_y"],
                s=misses_df["model_xg"] * 600 + 60,
                c="#ef4444", edgecolors="white", alpha=0.8, label="No Goal", ax=ax_sm,
            )
        if not goals_df.empty:
            half_pitch.scatter(
                goals_df["shot_x"], goals_df["shot_y"],
                s=goals_df["model_xg"] * 600 + 80,
                c="#22c55e", edgecolors="white", marker="*", label="Goal", ax=ax_sm,
            )
        ax_sm.legend(facecolor="#1e293b", labelcolor="white", loc="lower left")
        st.pyplot(fig_sm)
        plt.close(fig_sm)

# --- TAB 3: LIVE XG SIMULATOR ---
with tab3:
    st.subheader("Interactive xG Shot Simulator (Powered by Your HistGradientBoosting Model)")
    model = load_model()

    sim_col1, sim_col2 = st.columns([1, 1.2])
    with sim_col1:
        sx = st.slider("Pitch X Coordinate (60 = Halfway, 120 = Goal Line)", 75.0, 119.5, 108.0, 0.5)
        sy = st.slider("Pitch Y Coordinate (0 = Left Touchline, 40 = Center, 80 = Right)", 5.0, 75.0, 40.0, 0.5)
        defenders_cone = st.slider("Defenders Inside Shooting Triangle", 0, 6, 1)
        defenders_3m = st.slider("Defenders Within 3 Meters", 0, 4, 0)
        gk_dist = st.slider("Goalkeeper Distance From Goal Line (m)", 0.5, 15.0, 2.5, 0.5)
        body_part = st.selectbox("Body Part", ["Right Foot", "Left Foot", "Head", "Other"])
        technique = st.selectbox("Shot Technique", ["Normal", "Volley", "Half Volley", "Lob", "Diving Header"])
        play_pattern = st.selectbox(
            "Play Pattern", ["Regular Play", "From Counter", "From Corner", "From Free Kick", "From Throw In"]
        )
        c_flag1, c_flag2, c_flag3 = st.columns(3)
        is_first_time = int(c_flag1.checkbox("First-Time Shot"))
        is_one_on_one = int(c_flag2.checkbox("1v1 vs GK"))
        is_under_pressure = int(c_flag3.checkbox("Under Pressure"))

    dist = float(np.hypot(120.0 - sx, 40.0 - sy))
    angle = float(abs(np.arctan2(44.0 - sy, 120.0 - sx) - np.arctan2(36.0 - sy, 120.0 - sx)))

    input_row = pd.DataFrame([{
        "distance_to_goal": dist,
        "log_distance": np.log1p(dist),
        "shot_angle": angle,
        "dist_x_angle": dist * angle,
        "shot_x": sx,
        "shot_y": sy,
        "defenders_in_cone": defenders_cone,
        "defenders_within_3m": defenders_3m,
        "gk_dist_to_goal": gk_dist,
        "is_first_time": is_first_time,
        "is_one_on_one": is_one_on_one,
        "is_open_goal": 0,
        "is_under_pressure": is_under_pressure,
        "play_pattern": play_pattern,
        "shot_body_part": body_part,
        "shot_technique": technique,
        "shot_type": "Open Play",
    }])

    pred_xg = float(model.predict_proba(input_row)[0, 1])

    with sim_col2:
        st.metric("Predicted Goal Probability (xG)", f"{pred_xg:.1%}", delta=f"Distance: {dist:.1f}m | Angle: {np.degrees(angle):.1f}°")
        sim_pitch = Pitch(
            pitch_type="statsbomb", half=True, line_zorder=2, pitch_color="#1e293b", line_color="#e2e8f0"
        )
        fig_sim, ax_sim = sim_pitch.draw(figsize=(7, 5))
        fig_sim.set_facecolor("#1e293b")
        sim_pitch.lines(sx, sy, 120, 36, color="#38bdf8", lw=1.5, linestyle="--", ax=ax_sim)
        sim_pitch.lines(sx, sy, 120, 44, color="#38bdf8", lw=1.5, linestyle="--", ax=ax_sim)
        sim_pitch.scatter(sx, sy, s=pred_xg * 900 + 120, c="#facc15", edgecolors="white", zorder=5, ax=ax_sim)
        st.pyplot(fig_sim)
        plt.close(fig_sim)