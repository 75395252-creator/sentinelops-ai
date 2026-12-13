import os
import sys
from pathlib import Path

# Agrega la raíz del proyecto al PYTHONPATH para importar 'src' sin errores
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from src.data.seed_data import generate_traffic_batch
from src.data.database import FEATURE_COLUMNS

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(
    page_title="SentinelOps | API Anomaly & Self-Healing Console",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Estilos Enterprise Light-Slate con contraste garantizado
st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    header[data-testid="stHeader"] {
        background-color: #F8FAFC;
    }
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] span {
        color: #0F172A !important;
    }
    .stMarkdown h1, .stMarkdown h2, .stMarkdown h3, .stMarkdown h4, .stMarkdown p {
        color: #0F172A;
    }
    .top-header {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 18px 24px;
        margin-bottom: 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
    }
    .header-title {
        font-size: 1.45rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .header-subtitle {
        font-size: 0.88rem;
        color: #475569;
        margin: 4px 0 0 0;
    }
    .status-pill {
        display: inline-block;
        padding: 5px 12px;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.02em;
    }
    .pill-online {
        background-color: #ECFDF5;
        color: #047857;
        border: 1px solid #A7F3D0;
    }
    .pill-offline {
        background-color: #FEF2F2;
        color: #B91C1C;
        border: 1px solid #FECACA;
    }
    .kpi-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 10px;
        padding: 16px 20px;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        color: #64748B;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 700;
        color: #0F172A;
        font-variant-numeric: tabular-nums;
        line-height: 1.2;
    }
    .kpi-foot {
        font-size: 0.8rem;
        color: #475569;
        margin-top: 6px;
    }
    /* Botones secundarios (fondo blanco, texto oscuro) */
    button[kind="secondary"],
    button[data-testid="stBaseButton-secondary"] {
        background-color: #FFFFFF !important;
        color: #0F172A !important;
        border: 1px solid #CBD5E1 !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
    }
    button[kind="secondary"]:hover,
    button[data-testid="stBaseButton-secondary"]:hover {
        background-color: #F1F5F9 !important;
        border-color: #94A3B8 !important;
    }
    /* Botón primario DDoS (rojo intenso, texto blanco) */
    button[kind="primary"],
    button[data-testid="stBaseButton-primary"] {
        background-color: #DC2626 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 7px !important;
        font-weight: 600 !important;
    }
    button[kind="primary"] p,
    button[data-testid="stBaseButton-primary"] p {
        color: #FFFFFF !important;
    }
    button[kind="primary"]:hover,
    button[data-testid="stBaseButton-primary"]:hover {
        background-color: #B91C1C !important;
    }
    /* Pestañas visibles */
    button[data-baseweb="tab"] p {
        color: #475569 !important;
        font-weight: 600 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] p {
        color: #2563EB !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def get_api_health() -> tuple[bool, str]:
    try:
        res = requests.get(f"{API_URL}/health", timeout=4)
        if res.status_code == 200:
            data = res.json()
            return True, data.get("active_model_version", "v1")
    except Exception:
        pass
    return False, "Connecting..."


def send_simulated_batch(regime: str, batch_size: int) -> int:
    df_sim = generate_traffic_batch(n_samples=batch_size, regime=regime, seed=None)
    sent = 0
    for _, row in df_sim.iterrows():
        payload = {col: float(row[col]) for col in FEATURE_COLUMNS}
        payload["unique_endpoints_count"] = int(row["unique_endpoints_count"])
        payload["traffic_regime"] = regime
        try:
            r = requests.post(f"{API_URL}/predict", json=payload, timeout=5)
            if r.status_code == 200:
                sent += 1
        except Exception:
            break
    return sent


is_online, active_version = get_api_health()
pill_class = "pill-online" if is_online else "pill-offline"
pill_text = f"SYSTEM ONLINE · {active_version}" if is_online else "BACKEND WARMING UP"

# Cabecera ejecutiva
st.markdown(
    f"""
    <div class="top-header">
        <div>
            <p class="header-title">SentinelOps Observability &amp; Autonomous Guard</p>
            <p class="header-subtitle">Unsupervised Isolation Forest + PCA Detection · LinUCB Contextual Bandit Mitigation · Automated Drift Retraining</p>
        </div>
        <div>
            <span class="status-pill {pill_class}">{pill_text}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Barra lateral de control
with st.sidebar:
    st.markdown("### Traffic Injection Simulator")
    st.caption("Stream synthetic HTTP feature windows to evaluate live inference and drift response.")
    batch_size = st.slider("Requests per batch", min_value=10, max_value=60, value=30, step=5)

    if st.button("Inject Normal Baseline Traffic", use_container_width=True):
        with st.spinner("Streaming normal traffic..."):
            count = send_simulated_batch("normal", batch_size)
        st.success(f"Processed {count} baseline requests.")

    if st.button("Inject DDoS / Bot Surge", type="primary", use_container_width=True):
        with st.spinner("Simulating anomalous attack..."):
            count = send_simulated_batch("ddos", batch_size)
        st.warning(f"Processed {count} anomalous requests.")

    if st.button("Inject Black Friday Surge (Drift)", use_container_width=True):
        with st.spinner("Streaming high-volume legitimate shift..."):
            count = send_simulated_batch("black_friday", batch_size)
        st.info(f"Processed {count} Black Friday requests. Run Drift Check next.")

    st.divider()
    st.markdown("### MLOps Lifecycle Controls")
    st.caption("Trigger statistical drift audit or pull the latest promoted model from Hugging Face Hub.")

    if st.button("Evaluate Data Drift & Trigger CT", use_container_width=True):
        with st.spinner("Running Evidently AI statistical audit..."):
            try:
                drift_res = requests.post(f"{API_URL}/drift-check", timeout=15).json()
                st.session_state["last_drift"] = drift_res
            except Exception as exc:
                st.error(f"Drift check error: {exc}")

    if st.button("Hot-Reload Production Model", use_container_width=True):
        try:
            res = requests.post(f"{API_URL}/reload-model", timeout=12).json()
            st.success(f"Active model updated: {res.get('active_model_version')}")
            st.rerun()
        except Exception as exc:
            st.error(f"Reload error: {exc}")

# Consulta de registros recientes
df_live = pd.DataFrame()
try:
    logs_resp = requests.get(f"{API_URL}/recent-logs?limit=200", timeout=5)
    if logs_resp.status_code == 200:
        df_logs = pd.DataFrame(logs_resp.json())
        if not df_logs.empty and "rl_action" in df_logs.columns:
            mask = df_logs["rl_action"].notna() & (~df_logs["rl_action"].astype(str).isin(["0", "", "None"]))
            df_live = df_logs[mask].copy()
except Exception:
    pass

# Fila de 4 tarjetas KPI
total_req = len(df_live)
anomalies_count = int(df_live["is_anomaly"].sum()) if total_req > 0 else 0
anomaly_rate = (anomalies_count / total_req * 100) if total_req > 0 else 0.0
cum_reward = float(df_live["reward"].sum()) if total_req > 0 else 0.0
avg_latency = float(df_live["avg_latency_ms"].mean()) if total_req > 0 else 0.0

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid #2563EB;">
            <div class="kpi-label">Inspected Traffic Window</div>
            <div class="kpi-value">{total_req:,}</div>
            <div class="kpi-foot">Avg latency: {avg_latency:.1f} ms</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c2:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid #DC2626;">
            <div class="kpi-label">Detected Anomalies</div>
            <div class="kpi-value">{anomalies_count:,}</div>
            <div class="kpi-foot">{anomaly_rate:.1f}% of inspected window</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c3:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid #059669;">
            <div class="kpi-label">RL Cumulative Reward</div>
            <div class="kpi-value">{cum_reward:+.1f}</div>
            <div class="kpi-foot">LinUCB online policy score</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
with c4:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top: 3px solid #4F46E5;">
            <div class="kpi-label">Registry Artifact</div>
            <div class="kpi-value" style="font-size: 1.3rem; padding-top: 4px;">{active_version}</div>
            <div class="kpi-foot">Hugging Face Model Hub</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("<div style='height: 16px;'></div>", unsafe_allow_html=True)

# Pestañas principales
tab_telemetry, tab_mlops, tab_logs = st.tabs(
    ["Live Telemetry & RL Policy", "Data Drift & MLOps Diagnostics", "Inference Audit Log"]
)

with tab_telemetry:
    if df_live.empty:
        st.info("No live inference events recorded yet. Use the left simulator panel to inject a traffic batch.")
    else:
        df_live["Classification"] = df_live["is_anomaly"].map({0: "Normal Baseline", 1: "Anomaly Detected"})
        col_left, col_right = st.columns([1.15, 1])

        with col_left:
            st.markdown("#### Unsupervised Decision Boundary (Throughput vs. Latency)")
            fig_scatter = px.scatter(
                df_live,
                x="requests_per_min",
                y="avg_latency_ms",
                color="Classification",
                symbol="traffic_regime",
                template="plotly_white",
                color_discrete_map={
                    "Normal Baseline": "#2563EB",
                    "Anomaly Detected": "#DC2626",
                },
                hover_data=["anomaly_score", "rl_action", "error_4xx_5xx_ratio"],
                labels={
                    "requests_per_min": "Requests / Minute",
                    "avg_latency_ms": "Average Latency (ms)",
                    "traffic_regime": "Regime",
                },
            )
            fig_scatter.update_traces(marker=dict(size=9, opacity=0.85, line=dict(width=0.7, color="#FFFFFF")))
            fig_scatter.update_layout(
                font=dict(color="#0F172A"),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                margin=dict(l=16, r=16, t=24, b=16),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1, font=dict(color="#0F172A")),
                xaxis=dict(gridcolor="#E2E8F0", zeroline=False, title_font=dict(color="#0F172A"), tickfont=dict(color="#475569")),
                yaxis=dict(gridcolor="#E2E8F0", zeroline=False, title_font=dict(color="#0F172A"), tickfont=dict(color="#475569")),
            )
            st.plotly_chart(fig_scatter, use_container_width=True)

        with col_right:
            st.markdown("#### Autonomous Mitigation Policy Distribution")
            action_counts = df_live["rl_action"].value_counts().reset_index()
            action_counts.columns = ["Action", "Requests"]
            action_colors = {
                "Allow": "#059669",
                "Rate-Limit 50%": "#D97706",
                "CAPTCHA Challenge": "#EA580C",
                "Block IP": "#DC2626",
            }
            fig_bar = px.bar(
                action_counts,
                x="Action",
                y="Requests",
                color="Action",
                template="plotly_white",
                color_discrete_map=action_colors,
                text="Requests",
            )
            fig_bar.update_traces(
                textposition="outside",
                textfont=dict(color="#0F172A", size=12),
                marker_line_width=0,
            )
            fig_bar.update_layout(
                showlegend=False,
                font=dict(color="#0F172A"),
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                margin=dict(l=16, r=16, t=24, b=16),
                xaxis=dict(gridcolor="#E2E8F0", title_font=dict(color="#0F172A"), tickfont=dict(color="#0F172A")),
                yaxis=dict(
                    gridcolor="#E2E8F0",
                    range=[0, action_counts["Requests"].max() * 1.18],
                    title_font=dict(color="#0F172A"),
                    tickfont=dict(color="#475569"),
                ),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Curva de recompensa acumulada en el tiempo
        st.markdown("#### LinUCB Cumulative Reward Trajectory")
        df_ordered = df_live.sort_values("id").copy()
        df_ordered["Step"] = range(1, len(df_ordered) + 1)
        df_ordered["Cumulative Reward"] = df_ordered["reward"].cumsum()

        fig_line = go.Figure()
        fig_line.add_trace(
            go.Scatter(
                x=df_ordered["Step"],
                y=df_ordered["Cumulative Reward"],
                mode="lines",
                line=dict(color="#2563EB", width=2.5),
                fill="tozeroy",
                fillcolor="rgba(37, 99, 235, 0.08)",
                name="Cumulative Reward",
            )
        )
        fig_line.update_layout(
            height=250,
            template="plotly_white",
            font=dict(color="#0F172A"),
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=16, r=16, t=12, b=16),
            xaxis=dict(title="Evaluated Request Sequence", gridcolor="#E2E8F0", title_font=dict(color="#0F172A"), tickfont=dict(color="#475569")),
            yaxis=dict(title="Cumulative Reward", gridcolor="#E2E8F0", title_font=dict(color="#0F172A"), tickfont=dict(color="#475569")),
        )
        st.plotly_chart(fig_line, use_container_width=True)

with tab_mlops:
    st.markdown("#### Evidently AI Statistical Data Drift Monitor")
    st.write(
        "Compares live production feature distributions against the reference baseline (`reference_traffic.parquet`). "
        "When drifted columns exceed **35%**, a `repository_dispatch` webhook triggers GitHub Actions Continuous Training."
    )

    if "last_drift" in st.session_state:
        drift_info = st.session_state["last_drift"]
        m1, m2, m3 = st.columns(3)
        m1.metric("Dataset Drift Detected", "YES" if drift_info.get("drift_detected") else "NO")
        m2.metric("Drifted Feature Share", f"{drift_info.get('drift_share', 0) * 100:.1f}%")
        m3.metric("GitHub CT Triggered", "DISPATCHED" if drift_info.get("github_workflow_triggered") else "STANDBY")
        with st.expander("Raw Evidently Diagnostic Payload", expanded=False):
            st.json(drift_info)
    else:
        st.info("Click **Evaluate Data Drift & Trigger CT** in the sidebar to run a statistical comparison.")

with tab_logs:
    st.markdown("#### Recent Inference & Mitigation Audit Table")
    if df_live.empty:
        st.info("No audit records available yet.")
    else:
        display_cols = [
            "id",
            "traffic_regime",
            "requests_per_min",
            "avg_latency_ms",
            "error_4xx_5xx_ratio",
            "anomaly_score",
            "is_anomaly",
            "rl_action",
            "reward",
        ]
        st.dataframe(
            df_live[display_cols].head(30),
            use_container_width=True,
            hide_index=True,
        )