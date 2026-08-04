"""
Dashboard Streamlit — Mini-Projet RL.

Pages :
1. Vue d'ensemble       — KPIs + graphiques principaux
2. Carte des arrets     — carte interactive Mghila + table
3. Analyse demande      — heatmaps + distributions
4. Comparaison politiques — Q-learning vs DQN vs baselines
5. Demo temps reel      — simulation live de la navette
6. Test personnalise    — scenarios personnalisables
7. Entrainement live    — entrainer agent depuis l'UI
8. Documentation        — docs in-app
9. Securite             — module securite MD3SI

Usage :
    streamlit run dashboard/app.py
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "security"))

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import plotly.express as px
import plotly.graph_objects as go

# ============================================================
# PAGE CONFIG
# ============================================================
st.set_page_config(
    page_title="USMS Shuttle RL — DS-G04",
    page_icon="🚌",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ============================================================
# DARK MODE THEME
# ============================================================
st.markdown("""
<style>
    /* Force dark theme */
    .stApp {
        background-color: #0E1117;
        color: #E0E0E0;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #161B22;
        border-right: 1px solid #30363D;
    }
    section[data-testid="stSidebar"] .stMarkdown, section[data-testid="stSidebar"] .stText {
        color: #E0E0E0;
    }

    /* Headers */
    .main-header {
        font-size: 2.2rem;
        font-weight: 800;
        color: #FFFFFF;
        text-align: center;
        margin-bottom: 0.3rem;
        letter-spacing: -0.5px;
    }
    .sub-header {
        font-size: 1rem;
        color: #8B949E;
        text-align: center;
        margin-bottom: 1.5rem;
    }
    .page-title {
        font-size: 1.8rem;
        font-weight: 700;
        color: #FFFFFF;
        margin-bottom: 1rem;
        padding-bottom: 0.5rem;
        border-bottom: 2px solid #1B6B7A;
    }

    /* KPI cards */
    .kpi-card {
        background: linear-gradient(135deg, #161B22 0%, #1F2937 100%);
        padding: 1.2rem 1.5rem;
        border-radius: 10px;
        border-left: 4px solid #37DCF2;
        box-shadow: 0 4px 12px rgba(0,0,0,0.3);
        transition: transform 0.2s;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(55, 220, 242, 0.15);
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        color: #37DCF2;
        line-height: 1.2;
    }
    .kpi-label {
        font-size: 0.85rem;
        color: #8B949E;
        margin-top: 0.3rem;
    }

    /* Cards */
    .info-card {
        background-color: #161B22;
        border: 1px solid #30363D;
        border-radius: 8px;
        padding: 1.2rem;
        margin-bottom: 1rem;
    }
    .info-card h3 {
        color: #37DCF2;
        font-size: 1.1rem;
        margin-bottom: 0.6rem;
    }
    .info-card p, .info-card li {
        color: #C9D1D9;
        font-size: 0.92rem;
        line-height: 1.5;
    }

    /* Tables */
    .stDataFrame, .stTable {
        background-color: #161B22;
    }

    /* Buttons */
    .stButton > button {
        background-color: #1B6B7A;
        color: white;
        border: none;
        border-radius: 6px;
        font-weight: 600;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        background-color: #37DCF2;
        color: #0E1117;
    }

    /* Plotly charts transparent background */
    .js-plotly-plot .plotly .plot-container {
        background-color: transparent !important;
    }

    /* Footer */
    .footer {
        text-align: center;
        color: #6E7681;
        font-size: 0.8rem;
        padding: 1.5rem 0 0.5rem 0;
        border-top: 1px solid #21262D;
        margin-top: 2rem;
    }

    /* Tabs */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
        background-color: #161B22;
        border-radius: 8px 8px 0 0;
        padding: 0.5rem 0.5rem 0;
    }
    .stTabs [data-baseweb="tab"] {
        background-color: #21262D;
        color: #8B949E;
        border-radius: 6px 6px 0 0;
        padding: 0.5rem 1rem;
        font-weight: 500;
    }
    .stTabs [aria-selected="true"] {
        background-color: #1B6B7A !important;
        color: #FFFFFF !important;
    }

    /* Status badges */
    .badge {
        display: inline-block;
        padding: 0.25rem 0.7rem;
        border-radius: 12px;
        font-size: 0.75rem;
        font-weight: 600;
        margin-right: 0.4rem;
    }
    .badge-success { background-color: #238636; color: white; }
    .badge-warning { background-color: #D29922; color: #0E1117; }
    .badge-info    { background-color: #1F6FEB; color: white; }

    /* Code blocks */
    .stCodeBlock {
        background-color: #161B22;
        border-radius: 6px;
    }

    /* Map container */
    .stMarkdown iframe {
        border-radius: 10px;
        border: 1px solid #30363D !important;
    }
</style>
""", unsafe_allow_html=True)


# ============================================================
# DATA LOADERS (cached)
# ============================================================
@st.cache_data
def load_demand_data():
    path = ROOT / "data" / "shuttle_demand.csv"
    if path.exists():
        return pd.read_csv(path)
    return None

@st.cache_data
def load_stops():
    return pd.read_csv(ROOT / "data" / "stops.csv")

@st.cache_data
def load_eval_rewards():
    rewards = {}
    for name, p in [
        ("Q-learning", ROOT / "models" / "q_learning_eval_rewards.npy"),
        ("DQN", ROOT / "models" / "dqn_eval_rewards.npy"),
    ]:
        if p.exists():
            rewards[name] = np.load(p)
    return rewards

@st.cache_resource
def load_env():
    from src.env.shuttle_env import ShuttleEnv
    return ShuttleEnv(seed=42)

@st.cache_resource
def load_qlearning():
    p = ROOT / "models" / "q_learning_baseline.pkl"
    if p.exists():
        from src.agents.q_learning import QLearningAgent
        agent = QLearningAgent()
        agent.load(p)
        return agent
    return None

@st.cache_resource
def load_dqn():
    p = ROOT / "models" / "dqn_agent.pth"
    if p.exists():
        import torch
        from src.agents.dqn import DQNAgent
        agent = DQNAgent(state_dim=4, n_actions=3, device="cpu")
        agent.load(p)
        return agent
    return None


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown("## 🚌 USMS Shuttle RL")
    st.markdown("**Mini-Projet RL**")
    st.markdown("---")
    page = st.radio(
        "📋 Navigation",
        [
            "📊 Vue d'ensemble",
            "🗺️ Carte des arrêts",
            "📈 Analyse demande",
            "🏆 Comparaison politiques",
            "▶️ Démo temps réel",
            "🎯 Test personnalisé",
            "🎓 Entraînement live",
            "📚 Documentation",
            "🔒 Sécurité",
        ],
        index=0,
    )
    st.markdown("---")
    st.markdown("**👥 Groupe DS-G04**")
    st.markdown("<small>• Abdessamad Hariri<br>• Achraf Choukroun<br>• Abdellah Amjoud</small>", unsafe_allow_html=True)
    st.markdown("**👨‍🏫 Encadrants**")
    st.markdown("<small>• Hamza Allaga<br>• Meriem El Harkaoui</small>", unsafe_allow_html=True)
    st.markdown("**🏫 USMS — Beni Mellal**")
    st.markdown("<small>Filière MD3SI — 2026</small>", unsafe_allow_html=True)


# ============================================================
# HELPER: KPI cards
# ============================================================
def kpi_card(value, label, col):
    col.markdown(
        f'<div class="kpi-card"><div class="kpi-value">{value}</div>'
        f'<div class="kpi-label">{label}</div></div>',
        unsafe_allow_html=True,
    )


# ============================================================
# PAGE 1: VUE D'ENSEMBLE
# ============================================================
if page == "📊 Vue d'ensemble":

    st.markdown('<div class="main-header">🚌 USMS Shuttle RL Dashboard</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">Système d\'ordonnancement adaptatif des navettes — Campus Mghila, Beni Mellal</div>', unsafe_allow_html=True)

    df = load_demand_data()

    if df is None:
        st.warning("⚠️ Dataset non trouvé. Lancez `python data/generate_dataset.py` d'abord.")
    else:
        # KPI row
        c1, c2, c3, c4 = st.columns(4)
        kpi_card(f"{df['students_waiting'].sum():,}", "Étudiants en attente (total)", c1)
        kpi_card(f"{df['students_boarded'].sum():,}", "Étudiants transportés", c2)
        kpi_card(f"{df['avg_wait_time_min'].mean():.1f} min", "Temps d'attente moyen", c3)
        kpi_card(f"{df['date'].nunique()}", "Jours simulés", c4)

        st.markdown("")

        # Charts row 1
        c1, c2 = st.columns([2, 1])
        with c1:
            st.markdown("##### 📈 Demande moyenne par créneau horaire")
            demand_slot = df.groupby("time_slot")["students_waiting"].mean().reset_index()
            fig = px.area(demand_slot, x="time_slot", y="students_waiting",
                          labels={"time_slot": "Créneau", "students_waiting": "Étudiants"})
            fig.update_traces(line_color="#37DCF2", fill="tozeroy",
                              fillcolor="rgba(55,220,242,0.2)")
            fig.update_layout(
                plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                font_color="#E0E0E0", height=350,
                xaxis_tickangle=-45, showlegend=False,
            )
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("##### 🌦️ Impact météo")
            weather = df.groupby("weather_binary")["students_waiting"].mean().reset_index()
            weather["Météo"] = weather["weather_binary"].map({0: "Sec", 1: "Pluie"})
            fig = px.bar(weather, x="Météo", y="students_waiting", color="Météo",
                         color_discrete_map={"Sec": "#D29922", "Pluie": "#1F6FEB"})
            fig.update_layout(plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                              font_color="#E0E0E0", height=350, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        # Charts row 2
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### 📊 Demande par type d'arrêt")
            t = df.groupby("stop_type")["students_waiting"].mean().reset_index()
            fig = px.bar(t, x="stop_type", y="students_waiting", color="stop_type",
                         color_discrete_sequence=["#1B6B7A", "#D29922", "#238636"])
            fig.update_layout(plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                              font_color="#E0E0E0", height=320, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)

        with c2:
            st.markdown("##### 📅 Variation hebdomadaire")
            order = ["Lundi","Mardi","Mercredi","Jeudi","Vendredi","Samedi","Dimanche"]
            dow = df.groupby("day_of_week")["students_waiting"].mean().reindex(order).reset_index()
            fig = px.bar(dow, x="day_of_week", y="students_waiting",
                         color_discrete_sequence=["#37DCF2"])
            fig.update_layout(plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                              font_color="#E0E0E0", height=320, showlegend=False)
            st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE 2: CARTE DES ARRÊTS
# ============================================================
elif page == "🗺️ Carte des arrêts":
    st.markdown('<div class="page-title">🗺️ Carte des arrêts USMS — Campus Mghila</div>', unsafe_allow_html=True)
    st.markdown("Visualisation interactive des 8 arrêts desservis par les navettes USMS. "
                "Les 6 premiers arrêts (FP, FST, EST, ENCG, RA, RB) sont situés dans la zone "
                "**Mghila** du campus. Les 2 autres (GAR, CTR) sont des points de transit externes.")

    try:
        import folium
        from streamlit_folium import st_folium

        stops_df = load_stops()

        # Center on Mghila campus (coordonnees verifiees)
        m = folium.Map(location=[32.3740, -6.3180], zoom_start=15, tiles="OpenStreetMap")

        colors = {"faculty": "blue", "residence": "red", "transit": "green"}
        icons = {"faculty": "graduation-cap", "residence": "home", "transit": "map-marker"}

        for _, row in stops_df.iterrows():
            folium.Marker(
                location=[row["latitude"], row["longitude"]],
                popup=folium.Popup(
                    f"<b style='color:#1B6B7A'>{row['stop_id']}</b><br>"
                    f"<b>{row['stop_name']}</b><br>"
                    f"<i>Type:</i> {row['stop_type']}<br>"
                    f"<i>Coord:</i> {row['latitude']:.5f}, {row['longitude']:.5f}",
                    max_width=250,
                ),
                tooltip=f"{row['stop_id']} — {row['stop_name']}",
                icon=folium.Icon(color=colors.get(row["stop_type"], "gray"),
                                 icon=icons.get(row["stop_type"], "info-sign"),
                                 prefix="fa"),
            ).add_to(m)

        # Draw a circle around the Mghila cluster
        mghila_center = [32.3745, -6.3180]
        folium.Circle(
            location=mghila_center, radius=500,
            color="#1B6B7A", fill=True, fill_color="#1B6B7A",
            fill_opacity=0.1, weight=2, dash_array="5,5",
            tooltip="Zone Mghila (campus USMS)",
        ).add_to(m)

        folium.LayerControl().add_to(m)

        st_folium(m, width=900, height=500, returned_objects=["last_object_clicked"])

        # Table
        st.markdown("##### 📋 Liste des arrêts")
        st.dataframe(stops_df, use_container_width=True, hide_index=True)

    except ImportError:
        st.error("Installez folium + streamlit-folium : `pip install folium streamlit-folium`")
        st.dataframe(load_stops())


# ============================================================
# PAGE 3: ANALYSE DEMANDE
# ============================================================
elif page == "📈 Analyse demande":
    st.markdown('<div class="page-title">📈 Analyse approfondie de la demande</div>', unsafe_allow_html=True)

    df = load_demand_data()
    if df is None:
        st.warning("Dataset non trouvé")
        st.stop()

    # Filters
    c1, c2 = st.columns(2)
    with c1:
        stop_filter = st.multiselect("Arrêts :", df["stop_id"].unique(),
                                     default=df["stop_id"].unique()[:4])
    with c2:
        day_filter = st.multiselect("Jours :", df["day_of_week"].unique(),
                                    default=["Lundi", "Mardi", "Mercredi"])

    filtered = df[df["stop_id"].isin(stop_filter) & df["day_of_week"].isin(day_filter)]

    # Heatmap
    st.markdown("##### 🔥 Heatmap demande (arrêt × créneau)")
    pivot = filtered.pivot_table(values="students_waiting", index="stop_name", columns="time_slot", aggfunc="mean")
    fig = px.imshow(pivot, color_continuous_scale="Tealgrn",
                    labels=dict(x="Créneau", y="Arrêt", color="Demande"))
    fig.update_layout(plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                      font_color="#E0E0E0", height=400)
    st.plotly_chart(fig, use_container_width=True)

    # Distribution wait time
    st.markdown("##### ⏱️ Distribution du temps d'attente")
    fig = px.histogram(filtered, x="avg_wait_time_min", nbins=30, color="stop_type",
                       marginal="box", labels={"avg_wait_time_min": "Temps d'attente (min)"})
    fig.update_layout(plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                      font_color="#E0E0E0", height=380)
    st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE 4: COMPARAISON POLITIQUES
# ============================================================
elif page == "🏆 Comparaison politiques":
    st.markdown('<div class="page-title">🏆 Comparaison des politiques RL</div>', unsafe_allow_html=True)

    eval_rewards = load_eval_rewards()
    if not eval_rewards:
        st.warning("⚠️ Aucun modèle entraîné. Lancez :")
        st.code("python src/train_q_learning.py\npython src/train_dqn.py")
        st.stop()

    # Boxplot
    st.markdown("##### 📊 Récompenses par politique")
    fig = go.Figure()
    colors = {"Q-learning": "#1B6B7A", "DQN": "#37DCF2"}
    for name, rewards in eval_rewards.items():
        fig.add_trace(go.Box(y=rewards, name=name, boxpoints="all", jitter=0.3,
                             marker_color=colors.get(name, "#8B949E"),
                             line_color=colors.get(name, "#8B949E")))
    fig.update_layout(plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                      font_color="#E0E0E0", height=450,
                      yaxis_title="Reward cumulé", xaxis_title="Politique")
    st.plotly_chart(fig, use_container_width=True)

    # Stats table
    st.markdown("##### 📋 Statistiques comparatives")
    stats = []
    for name, rewards in eval_rewards.items():
        stats.append({
            "Politique": name,
            "Reward moyen": f"{rewards.mean():.1f}",
            "Écart-type": f"{rewards.std():.1f}",
            "Min": f"{rewards.min():.1f}",
            "Max": f"{rewards.max():.1f}",
            "Médiane": f"{np.median(rewards):.1f}",
        })
    st.dataframe(pd.DataFrame(stats), use_container_width=True, hide_index=True)

    # Improvement
    if len(eval_rewards) >= 2:
        names = list(eval_rewards.keys())
        r1, r2 = eval_rewards[names[0]], eval_rewards[names[1]]
        improvement = (r2.mean() - r1.mean()) / abs(r1.mean()) * 100
        sign = "📈" if improvement > 0 else "📉"
        st.info(f"{sign} **{names[1]}** est {'meilleur' if improvement > 0 else 'moins bon'} "
                f"que {names[0]} de **{abs(improvement):.1f}%**")


# ============================================================
# PAGE 5: DÉMO TEMPS RÉEL
# ============================================================
elif page == "▶️ Démo temps réel":
    st.markdown('<div class="page-title">▶️ Démo temps réel — Simulation live</div>', unsafe_allow_html=True)
    st.markdown("Visualisez le comportement d'un agent RL en temps réel sur une journée simulée.")

    env = load_env()

    # Controls
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        agent_choice = st.selectbox("Agent", ["Aléatoire", "Q-learning", "DQN"])
    with c2:
        speed = st.selectbox("Vitesse", ["Lent (0.5s)", "Normal (0.2s)", "Rapide (0.05s)"])
    with c3:
        n_steps = st.slider("Nombre de pas", 10, 100, 50)
    with c4:
        seed = st.number_input("Seed", 1, 999, 42)

    # Speed mapping
    speed_map = {"Lent (0.5s)": 0.5, "Normal (0.2s)": 0.2, "Rapide (0.05s)": 0.05}
    delay = speed_map[speed]

    # Load agent
    agent = None
    if agent_choice == "Q-learning":
        agent = load_qlearning()
        if agent is None:
            st.warning("Modèle Q-learning non trouvé. Lancez `python src/train_q_learning.py`.")
            st.stop()
    elif agent_choice == "DQN":
        agent = load_dqn()
        if agent is None:
            st.warning("Modèle DQN non trouvé. Lancez `python src/train_dqn.py`.")
            st.stop()

    # Start button
    if st.button("▶️ Démarrer la simulation", type="primary"):
        # Placeholders for live updates
        info_col, chart_col = st.columns([1, 2])

        with info_col:
            st.markdown("##### 📍 État actuel")
            state_placeholder = st.empty()
            st.markdown("##### 📊 Métriques")
            metrics_placeholder = st.empty()

        with chart_col:
            st.markdown("##### 📈 Reward cumulé")
            chart_placeholder = st.empty()

        # Run simulation
        obs, info = env.reset(seed=int(seed))
        rewards_history = [0]
        steps_done = 0

        for step in range(n_steps):
            if agent is None:
                action = env.action_space.sample()
            else:
                action = agent.select_action(obs, greedy=True)
            obs, reward, terminated, truncated, info = env.step(action)
            rewards_history.append(rewards_history[-1] + reward)
            steps_done += 1

            # Update displays
            state_placeholder.markdown(f"""
            <div class="info-card">
                <p><b>📍 Arrêt :</b> {info['arret']} — {info['arret_name']}</p>
                <p><b>🕒 Créneau :</b> {info['creneau']}</p>
                <p><b>👥 Demande :</b> {info['demande']} étudiants</p>
                <p><b>🌧️ Météo :</b> {info['meteo']}</p>
                <p><b>🎯 Action :</b> {['🚌 Départ', '⏸️ Attente', '🔄 Redistribution'][action]}</p>
            </div>
            """, unsafe_allow_html=True)

            metrics_placeholder.markdown(f"""
            <div class="info-card">
                <p><b>📦 Livrés :</b> {info['total_delivered']}</p>
                <p><b>📏 Distance :</b> {info['total_distance_km']} km</p>
                <p><b>⏱️ Attente totale :</b> {info['total_wait_min']} min</p>
                <p><b>💰 Reward :</b> {rewards_history[-1]:.1f}</p>
            </div>
            """, unsafe_allow_html=True)

            # Update chart
            fig = go.Figure(go.Scatter(y=rewards_history, mode="lines+markers",
                                       line=dict(color="#37DCF2", width=3),
                                       marker=dict(size=6)))
            fig.update_layout(plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                              font_color="#E0E0E0", height=300,
                              xaxis_title="Step", yaxis_title="Reward cumulé",
                              margin=dict(l=20, r=20, t=20, b=20))
            chart_placeholder.plotly_chart(fig, use_container_width=True)

            if terminated or truncated:
                st.success(f"✅ Simulation terminée — {steps_done} pas effectués")
                break

            time.sleep(delay)


# ============================================================
# PAGE 6: TEST PERSONNALISÉ
# ============================================================
elif page == "🎯 Test personnalisé":
    st.markdown('<div class="page-title">🎯 Test personnalisé — Scénarios custom</div>', unsafe_allow_html=True)
    st.markdown("Définissez un scénario personnalisé et testez les politiques dessus.")

    with st.form("scenario_form"):
        st.markdown("##### ⚙️ Configuration du scénario")
        c1, c2 = st.columns(2)
        with c1:
            start_arret = st.selectbox("Arrêt de départ", ["FP","FST","EST","ENCG","RA","RB","GAR","CTR"])
            start_meteo = st.selectbox("Météo initiale", ["Sec", "Pluie"])
            n_episodes = st.slider("Nombre d'épisodes", 1, 50, 10)
        with c2:
            agent_choice = st.selectbox("Agent à tester", ["Aléatoire", "Q-learning", "DQN", "Comparaison"])
            start_creneau = st.slider("Créneau de départ (0-21)", 0, 21, 0)
            seed_base = st.number_input("Seed de base", 1, 999, 42)

        submitted = st.form_submit_button("🚀 Lancer le test")

    if submitted:
        env = load_env()
        agent = None
        if agent_choice in ("Q-learning", "Comparaison"):
            agent_ql = load_qlearning()
        if agent_choice in ("DQN", "Comparaison"):
            agent_dqn = load_dqn()

        results = {}

        def run_episode(ag, label):
            rewards = []
            for i in range(n_episodes):
                obs, info = env.reset(seed=int(seed_base) + i)
                # Manually set the start state
                env.current_arret = ["FP","FST","EST","ENCG","RA","RB","GAR","CTR"].index(start_arret)
                env.current_creneau = start_creneau
                env.current_meteo = 1 if start_meteo == "Pluie" else 0
                env.current_demande = env._get_demand(env.current_creneau, env.current_arret, env.current_meteo)
                obs = env._get_obs()

                total_reward = 0
                done = False
                while not done:
                    if ag is None:
                        action = env.action_space.sample()
                    else:
                        action = ag.select_action(obs, greedy=True)
                    obs, reward, terminated, truncated, info = env.step(action)
                    total_reward += reward
                    done = terminated or truncated
                rewards.append(total_reward)
            return np.array(rewards)

        # Run all relevant agents
        with st.spinner("Exécution des tests..."):
            if agent_choice == "Aléatoire":
                results["Aléatoire"] = run_episode(None, "Aléatoire")
            elif agent_choice == "Q-learning":
                if agent_ql:
                    results["Q-learning"] = run_episode(agent_ql, "Q-learning")
            elif agent_choice == "DQN":
                if agent_dqn:
                    results["DQN"] = run_episode(agent_dqn, "DQN")
            elif agent_choice == "Comparaison":
                results["Aléatoire"] = run_episode(None, "Aléatoire")
                if agent_ql:
                    results["Q-learning"] = run_episode(agent_ql, "Q-learning")
                if agent_dqn:
                    results["DQN"] = run_episode(agent_dqn, "DQN")

        # Results
        st.markdown("##### 📊 Résultats du scénario")
        st.markdown(f"**Configuration** : Départ {start_arret} à créneau {start_creneau}, "
                    f"météo {start_meteo}, {n_episodes} épisodes")

        if results:
            stats = []
            for name, rewards in results.items():
                stats.append({
                    "Agent": name,
                    "Reward moyen": f"{rewards.mean():.1f}",
                    "Écart-type": f"{rewards.std():.1f}",
                    "Min": f"{rewards.min():.1f}",
                    "Max": f"{rewards.max():.1f}",
                })
            st.dataframe(pd.DataFrame(stats), use_container_width=True, hide_index=True)

            # Boxplot
            fig = go.Figure()
            for name, rewards in results.items():
                fig.add_trace(go.Box(y=rewards, name=name, boxpoints="all"))
            fig.update_layout(plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                              font_color="#E0E0E0", height=400,
                              yaxis_title="Reward cumulé")
            st.plotly_chart(fig, use_container_width=True)


# ============================================================
# PAGE 7: ENTRAÎNEMENT LIVE
# ============================================================
elif page == "🎓 Entraînement live":
    st.markdown('<div class="page-title">🎓 Entraînement live</div>', unsafe_allow_html=True)
    st.markdown("Entraînez un agent Q-learning directement depuis l'interface et observez "
                "la courbe d'apprentissage en temps réel.")

    with st.form("train_form"):
        c1, c2 = st.columns(2)
        with c1:
            n_episodes = st.slider("Nombre d'épisodes", 50, 1000, 300, step=50)
            alpha = st.slider("Alpha (learning rate)", 0.01, 0.5, 0.1, step=0.01)
        with c2:
            gamma = st.slider("Gamma (discount)", 0.5, 0.99, 0.95, step=0.01)
            epsilon_start = st.slider("Epsilon initial", 0.1, 0.5, 0.3, step=0.05)

        submitted = st.form_submit_button("🚀 Démarrer l'entraînement")

    if submitted:
        from src.env.shuttle_env import ShuttleEnv
        from src.agents.q_learning import QLearningAgent

        env = ShuttleEnv(seed=42)
        agent = QLearningAgent(
            alpha=alpha, gamma=gamma,
            epsilon_start=epsilon_start, epsilon_end=0.05,
            epsilon_decay_episodes=int(n_episodes * 0.8),
        )

        # Placeholders
        progress_bar = st.progress(0)
        status_text = st.empty()
        chart_placeholder = st.empty()

        rewards_history = []
        epsilon_history = []

        # Train episode by episode
        for ep in range(n_episodes):
            obs, info = env.reset(seed=ep)
            agent.decay_epsilon(ep)
            total_reward = 0
            done = False
            while not done:
                action = agent.select_action(obs)
                next_obs, reward, terminated, truncated, info = env.step(action)
                done = terminated or truncated
                agent.update(obs, action, reward, next_obs, done)
                obs = next_obs
                total_reward += reward

            rewards_history.append(total_reward)
            epsilon_history.append(agent.epsilon)

            # Update progress every 10 episodes
            if (ep + 1) % 10 == 0 or ep == 0:
                progress = (ep + 1) / n_episodes
                progress_bar.progress(progress)
                avg = np.mean(rewards_history[-50:]) if len(rewards_history) >= 50 else np.mean(rewards_history)
                status_text.markdown(
                    f"**Episode {ep+1}/{n_episodes}** — "
                    f"Reward moy (50 derniers) : **{avg:.1f}** — "
                    f"Epsilon : **{agent.epsilon:.3f}**"
                )

                # Update chart
                fig = go.Figure()
                fig.add_trace(go.Scatter(y=rewards_history, mode="lines",
                                         name="Reward", line=dict(color="#37DCF2", width=1.5),
                                         opacity=0.5))
                window = min(50, len(rewards_history) // 3)
                if window > 1:
                    ma = pd.Series(rewards_history).rolling(window).mean()
                    fig.add_trace(go.Scatter(y=ma, mode="lines",
                                             name=f"MA({window})", line=dict(color="#1B6B7A", width=3)))
                fig.update_layout(plot_bgcolor="#0E1117", paper_bgcolor="#0E1117",
                                  font_color="#E0E0E0", height=400,
                                  xaxis_title="Episode", yaxis_title="Reward",
                                  showlegend=True, legend=dict(bgcolor="#161B22"))
                chart_placeholder.plotly_chart(fig, use_container_width=True)

        # Final eval
        mean_r, std_r, _ = agent.evaluate(env, n_episodes=20)
        st.success(f"✅ Entraînement terminé ! Reward moyen (éval) : **{mean_r:.1f} ± {std_r:.1f}**")

        # Save option
        if st.button("💾 Sauvegarder le modèle"):
            save_path = ROOT / "models" / "q_learning_live_trained.pkl"
            agent.save(save_path)
            st.success(f"Modèle sauvegardé : `{save_path}`")


# ============================================================
# PAGE 8: DOCUMENTATION
# ============================================================
elif page == "📚 Documentation":
    st.markdown('<div class="page-title">📚 Documentation</div>', unsafe_allow_html=True)

    tabs = st.tabs(["📖 Présentation", "🔧 Installation", "🚀 Utilisation",
                    "🧠 Algorithmes RL", "📁 Structure du projet", "❓ FAQ"])

    with tabs[0]:
        st.markdown("""
        <div class="info-card">
            <h3>À propos du projet</h3>
            <p>Ce projet implémente un système d'ordonnancement <b>adaptatif</b> des navettes
            universitaires de l'USMS Beni Mellal (campus Mghila) en utilisant le
            <b>Reinforcement Learning</b>.</p>
            <p>L'objectif est de remplacer les horaires fixes actuels par un système qui
            apprend de la demande réelle des étudiants pour optimiser :</p>
            <ul>
                <li>⏱️ Le temps d'attente moyen (objectif : &lt; 10 min)</li>
                <li>👥 Le nombre d'étudiants servis par jour</li>
                <li>💰 Le coût opérationnel (carburant)</li>
                <li>📊 Le taux d'occupation des navettes</li>
            </ul>
        </div>
        <div class="info-card">
            <h3>Le MDP</h3>
            <p>Le problème est modélisé comme un <b>Processus de Décision Markovien</b> :</p>
            <ul>
                <li><b>États S</b> : (créneau horaire, arrêt, demande, météo) — 3 168 états</li>
                <li><b>Actions A</b> : Départ, Attente, Redistribution — 3 actions</li>
                <li><b>Récompenses R</b> : +10/livré, -1/min attente, -5/vide, -2/km</li>
                <li><b>γ</b> : 0.95 (planning long terme)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with tabs[1]:
        st.markdown("""
        <div class="info-card">
            <h3>Prérequis</h3>
            <p>Python 3.10+ et pip.</p>
        </div>
        <div class="info-card">
            <h3>Installation</h3>
            <p>1. Cloner le dépôt :</p>
        </div>
        """, unsafe_allow_html=True)
        st.code("git clone <repo-url>\ncd shuttle_rl_project", language="bash")
        st.markdown('<div class="info-card"><p>2. Créer un environnement virtuel :</p></div>', unsafe_allow_html=True)
        st.code("python -m venv venv\nsource venv/bin/activate  # Linux/Mac\n# venv\\Scripts\\activate  # Windows", language="bash")
        st.markdown('<div class="info-card"><p>3. Installer les dépendances :</p></div>', unsafe_allow_html=True)
        st.code("pip install -r requirements.txt", language="bash")

    with tabs[2]:
        st.markdown("""
        <div class="info-card">
            <h3>Workflow standard</h3>
            <p>1. Générer les données (si non présentes) :</p>
        </div>
        """, unsafe_allow_html=True)
        st.code("python data/generate_dataset.py", language="bash")
        st.markdown('<div class="info-card"><p>2. Entraîner Q-learning (baseline) :</p></div>', unsafe_allow_html=True)
        st.code("python src/train_q_learning.py --episodes 5000", language="bash")
        st.markdown('<div class="info-card"><p>3. Entraîner DQN (contribution principale) :</p></div>', unsafe_allow_html=True)
        st.code("python src/train_dqn.py --episodes 2000", language="bash")
        st.markdown('<div class="info-card"><p>4. Évaluer et comparer :</p></div>', unsafe_allow_html=True)
        st.code("python src/evaluate.py --episodes 100", language="bash")
        st.markdown('<div class="info-card"><p>5. Lancer le dashboard :</p></div>', unsafe_allow_html=True)
        st.code("streamlit run dashboard/app.py", language="bash")

    with tabs[3]:
        st.markdown("""
        <div class="info-card">
            <h3>Q-learning tabulaire</h3>
            <p>Algorithme model-free off-policy. La Q-table contient
            <b>9 504 cellules</b> (22×8×9×2×3).</p>
            <p><b>Mise à jour</b> : Q(s,a) ← Q(s,a) + α[r + γ·max Q(s',a') - Q(s,a)]</p>
            <p><b>Hyperparamètres</b> : α=0.1, γ=0.95, ε: 0.3→0.05</p>
        </div>
        <div class="info-card">
            <h3>DQN (Deep Q-Network)</h3>
            <p>Remplace la Q-table par un réseau de neurones (≈25K paramètres).</p>
            <p><b>Architecture</b> : 4 → 128 → 128 → 64 → 3 (ReLU)</p>
            <p><b>Astuces de stabilisation</b> :</p>
            <ul>
                <li>Experience Replay (buffer 100K, batch 32)</li>
                <li>Target Network (copie tous les 1000 pas)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    with tabs[4]:
        st.markdown("""
        <div class="info-card">
            <h3>Structure des dossiers</h3>
        </div>
        """, unsafe_allow_html=True)
        st.code("""shuttle_rl_project/
├── src/
│   ├── env/shuttle_env.py          # Gymnasium env
│   ├── agents/
│   │   ├── q_learning.py           # Q-learning agent
│   │   └── dqn.py                  # DQN agent
│   ├── utils/replay_buffer.py      # Replay buffer
│   ├── train_q_learning.py         # Training script
│   ├── train_dqn.py                # Training script
│   └── evaluate.py                 # Evaluation
├── data/                           # Dataset CSV/JSON
├── models/                         # Saved models
├── security/security_module.py     # Security MD3SI
├── dashboard/app.py                # This dashboard
├── notebooks/                      # EDA notebooks
├── reports/                        # Figures + rapport
└── tests/                          # Unit tests""", language="bash")

    with tabs[5]:
        st.markdown("""
        <div class="info-card">
            <h3>Le DQN ne converge pas, que faire ?</h3>
            <p>Vérifiez : (1) learning rate trop élevé, (2) batch size trop petit,
            (3) target network pas assez souvent copié. Commencez par Q-learning
            comme baseline.</p>
        </div>
        <div class="info-card">
            <h3>Comment ajouter un nouvel arrêt ?</h3>
            <p>Modifiez <code>STOPS</code>, <code>STOP_NAMES</code>, <code>STOP_COORDS</code>,
            <code>STOP_TYPES</code> dans <code>src/env/shuttle_env.py</code> et régénérez
            le dataset.</p>
        </div>
        <div class="info-card">
            <h3>Le dashboard est lent</h3>
            <p>Réduisez le nombre d'épisodes dans la démo temps réel, ou utilisez
            la vitesse "Rapide".</p>
        </div>
        """, unsafe_allow_html=True)


# ============================================================
# PAGE 9: SÉCURITÉ
# ============================================================
elif page == "🔒 Sécurité":
    st.markdown('<div class="page-title">🔒 Module Sécurité MD3SI</div>', unsafe_allow_html=True)
    st.markdown("Implémentation des 4 axes de sécurité (chapitre 8 du cahier des charges).")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("""
        <div class="info-card">
            <h3>🔐 1. Anonymisation</h3>
            <ul>
                <li>SHA-256 + sel pour CNE/nom</li>
                <li>k-anonymat (k=5) pour quasi-identifiants</li>
                <li>Vault séparé pour le mapping</li>
            </ul>
        </div>
        <div class="info-card">
            <h3>🔑 2. Chiffrement</h3>
            <ul>
                <li>AES-256-GCM (au repos)</li>
                <li>TLS 1.3 (en transit)</li>
                <li>Rotation mensuelle des clés</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="info-card">
            <h3>👥 3. RBAC</h3>
            <table>
                <tr><th>Rôle</th><th>Permissions</th></tr>
                <tr><td>Admin</td><td>Accès complet</td></tr>
                <tr><td>Conducteur</td><td>Sa navette</td></tr>
                <tr><td>Étudiant</td><td>Lecture horaires</td></tr>
            </table>
        </div>
        <div class="info-card">
            <h3>🚨 4. Détection anomalies</h3>
            <ul>
                <li>Isolation Forest (force brute)</li>
                <li>Règles métier (abus)</li>
                <li>Pics de demande (DoS)</li>
            </ul>
        </div>
        """, unsafe_allow_html=True)

    # Interactive test
    st.markdown("---")
    st.markdown("##### 🧪 Test interactif : Anonymisation")
    test_id = st.text_input("Identifiant à anonymiser :", value="CNE123456")
    if st.button("Anonymiser"):
        try:
            from security_module import Anonymizer
            anon = Anonymizer()
            pseudo = anon.anonymize(test_id)
            st.success(f"**Pseudo-ID généré :** `{pseudo}`")
            st.info(f"**Reverse (admin only) :** `{anon.reverse(pseudo)}`")
            st.code(f"Âge 23 → k-anonymat → {anon.k_anonymize(23)}", language="text")
        except Exception as e:
            st.error(f"Erreur : {e}")

    st.markdown("---")
    st.markdown("##### ✅ Conformité loi 09-08 (Maroc)")
    st.markdown("""
    <div class="info-card">
        <ul>
            <li>✅ Finalité légitime (service public universitaire)</li>
            <li>✅ Proportionnalité (données nécessaires uniquement)</li>
            <li>✅ Conservation limitée (1 an glissant)</li>
            <li>✅ Droit d'accès et de rectification</li>
        </ul>
    </div>
    """, unsafe_allow_html=True)


# ============================================================
# FOOTER
# ============================================================
st.markdown("""
<div class="footer">
    Mini-Projet M122 — Reinforcement Learning — Groupe DS-G04 — MD3SI — USMS Beni Mellal — 2026<br>
</div>
""", unsafe_allow_html=True)
