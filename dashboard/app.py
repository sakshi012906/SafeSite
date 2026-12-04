
import streamlit as st
from datetime import datetime
from pathlib import Path

st.set_page_config(
    page_title="SafeSite Dashboard",
    page_icon="🦺",
    layout="wide",
    initial_sidebar_state="expanded"
)

REPORT_DIR = Path("reports")

# ---------------- CUSTOM CSS ----------------

st.markdown("""
<style>

.stApp {
    background: #f3f6fb;
    color: #172033;
}

.block-container {
    padding: 2rem 2.5rem;
    max-width: 1500px;
}

[data-testid="stSidebar"] {
    background: #101d35;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

h1, h2, h3 {
    color: #172b4d;
}

/* DASHBOARD CARDS */

.st-key-card_workers button,
.st-key-card_compliance button,
.st-key-card_missing button,
.st-key-card_zone button {

    width: 100%;
    min-height: 155px;

    background: white;
    color: #172b4d;

    border: 1px solid #e5eaf2;
    border-radius: 16px;

    padding: 20px;
    text-align: left;
    white-space: pre-wrap;

    font-size: 17px;
    font-weight: 650;

    box-shadow: 0 4px 15px rgba(30,50,80,0.06);

    transition: all 0.3s ease;
    cursor: pointer;
}

.st-key-card_workers button:hover,
.st-key-card_compliance button:hover,
.st-key-card_missing button:hover,
.st-key-card_zone button:hover {

    transform: translateY(-10px) scale(1.03);

    background: white;
    color: #2463eb;

    border: 1px solid #2463eb;

    box-shadow: 0 14px 30px rgba(36,99,235,0.18);
}

.st-key-card_workers button:active,
.st-key-card_compliance button:active,
.st-key-card_missing button:active,
.st-key-card_zone button:active {
    transform: translateY(-3px) scale(0.99);
}

/* GENERAL BUTTONS */

.stButton button,
.stDownloadButton button {
    border-radius: 9px;
    font-weight: 600;
    transition: all 0.2s ease;
}

.stButton button:hover,
.stDownloadButton button:hover {
    transform: translateY(-2px);
}

/* PANELS */

.panel {
    background: white;
    padding: 22px;
    border: 1px solid #e5eaf2;
    border-radius: 15px;
    box-shadow: 0 4px 15px rgba(30,50,80,0.04);
}

/* FOOTER */

footer {
    visibility: hidden;
}

#MainMenu {
    visibility: hidden;
}

hr {
    border-color: #e5eaf2;
}

</style>
""", unsafe_allow_html=True)


# ---------------- POPUP WINDOWS ----------------

@st.dialog("Worker Details", width="large")
def worker_popup():

    st.subheader("Worker Monitoring")

    st.info("Live worker data will appear after integration.")

    col1, col2 = st.columns(2)

    col1.metric("Workers Detected", "—")
    col2.metric("Tracking System", "ByteTrack")

    st.write("Detection Model: YOLO11n")
    st.write("Worker identification: Tracking IDs")


@st.dialog("PPE Compliance", width="large")
def compliance_popup():

    st.subheader("PPE Compliance Overview")

    for item in [
        "Helmet",
        "Safety Vest",
        "Gloves",
        "Glasses"
    ]:
        st.write(f"✓ {item}")

    st.info("Live compliance statistics will appear here.")


@st.dialog("Missing PPE Alerts", width="large")
def missing_popup():

    st.subheader("Potential PPE Violations")

    st.warning("No live alert records loaded yet.")

    st.write("Alert status: Human review required")
    st.write("Source: SafeSite alert manager")


@st.dialog("Restricted-Zone Violations", width="large")
def zone_popup():

    st.subheader("Restricted Area Monitoring")

    st.info("No live zone violation records loaded yet.")

    st.write("Zone detection: Configured")
    st.write("Worker entry monitoring: Configured")


@st.dialog("Live Monitoring", width="large")
def live_popup():

    st.subheader("Live Camera Monitoring")

    st.warning("Webcam integration is not connected yet.")

    st.write("Detection Model: YOLO11n")
    st.write("Tracking: ByteTrack")
    st.write("Camera: Not connected")


# ---------------- SIDEBAR ----------------

with st.sidebar:

    st.markdown("# 🦺 SafeSite")
    st.caption("AI WORKPLACE SAFETY SYSTEM")

    st.divider()

    page = st.radio(
        "NAVIGATION",
        [
            "Dashboard",
            "Live Monitoring",
            "PPE Compliance",
            "Safety Alerts",
            "Reports"
        ]
    )

    st.divider()

    st.markdown("### SYSTEM STATUS")
    st.success("Modules Configured")

    st.caption(datetime.now().strftime("%d %B %Y"))


# ---------------- HEADER ----------------

st.markdown("# Safety Dashboard")

st.markdown(
    "Monitor workers, PPE compliance and workplace safety violations."
)

st.divider()


# ---------------- DASHBOARD ----------------

if page == "Dashboard":

    st.subheader("Workplace Overview")

    st.caption("Hover over a card and click it to view details.")

    col1, col2, col3, col4 = st.columns(4)

    with col1:

        with st.container(key="card_workers"):

            if st.button(
                "👷 TOTAL WORKERS\n\n—\n\nView Worker Details",
                key="workers_button"
            ):
                worker_popup()

    with col2:

        with st.container(key="card_compliance"):

            if st.button(
                "🦺 PPE COMPLIANCE\n\n—\n\nView Compliance",
                key="compliance_button"
            ):
                compliance_popup()

    with col3:

        with st.container(key="card_missing"):

            if st.button(
                "⚠️ MISSING PPE ALERTS\n\n0\n\nView Alerts",
                key="missing_button"
            ):
                missing_popup()

    with col4:

        with st.container(key="card_zone"):

            if st.button(
                "🚨 ZONE VIOLATIONS\n\n0\n\nView Violations",
                key="zone_button"
            ):
                zone_popup()

    st.divider()

    left, right = st.columns(2)

    with left:

        st.markdown("""
        <div class="panel">
            <h3>🦺 PPE Monitoring</h3>
            <p style="color:#8492a6;">
                PPE compliance statistics will appear here
                after connecting live detection data.
            </p>
        </div>
        """, unsafe_allow_html=True)

    with right:

        st.markdown("""
        <div class="panel">
            <h3>🔔 Recent Safety Alerts</h3>
            <p style="color:#8492a6;">
                Recent alert records will appear here.
            </p>
        </div>
        """, unsafe_allow_html=True)

    st.divider()

    st.subheader("Detection System")

    a, b, c = st.columns(3)

    with a:
        st.success("YOLO11n — Configured")

    with b:
        st.success("ByteTrack — Configured")

    with c:
        st.success("Zone Monitoring — Configured")


# ---------------- LIVE MONITORING ----------------

elif page == "Live Monitoring":

    st.subheader("Live Worker Monitoring")

    if st.button("Open Live Monitoring"):
        live_popup()

    st.info("Live webcam integration will be added next.")


# ---------------- PPE COMPLIANCE ----------------

elif page == "PPE Compliance":

    st.subheader("PPE Compliance")

    if st.button("View PPE Details"):
        compliance_popup()


# ---------------- SAFETY ALERTS ----------------

elif page == "Safety Alerts":

    st.subheader("Safety Alerts")

    col1, col2 = st.columns(2)

    with col1:

        if st.button("Missing PPE Details"):
            missing_popup()

    with col2:

        if st.button("Restricted Zone Details"):
            zone_popup()


# ---------------- REPORTS ----------------

elif page == "Reports":

    st.subheader("Safety Reports")

    st.caption("Download your generated SafeSite reports.")

    st.divider()

    # PDF DOWNLOAD

    st.markdown("### 📄 PDF Safety Report")

    pdf_path = REPORT_DIR / "SafeSite_Safety_Report.pdf"

    if pdf_path.exists():

        with open(pdf_path, "rb") as file:

            st.download_button(
                label="⬇️ Download PDF Report",
                data=file,
                file_name="SafeSite_Safety_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

    else:

        st.warning("PDF report not found. Generate it first.")

    st.divider()

    # CSV DOWNLOADS

    st.markdown("### 📊 CSV Reports")

    csv_reports = [
        "worker_detection_report.csv",
        "ppe_compliance_report.csv",
        "missing_ppe_alerts.csv",
        "restricted_zone_violations.csv"
    ]

    for report_name in csv_reports:

        report_path = REPORT_DIR / report_name

        if report_path.exists():

            with open(report_path, "rb") as file:

                st.download_button(
                    label=f"⬇️ Download {report_name}",
                    data=file,
                    file_name=report_name,
                    mime="text/csv",
                    key=f"download_{report_name}",
                    use_container_width=True
                )

        else:

            st.warning(f"{report_name} not found.")

    st.divider()

    st.info(
        "These reports currently contain sample test records. "
        "Live detection data will be connected separately."
    )


# ---------------- FOOTER ----------------

st.divider()

st.markdown(
    """
    <p style="
        text-align:center;
        color:#94a3b8;
        font-size:12px;
    ">
    SafeSite | AI-Powered Workplace Safety Monitoring System
    </p>
    """,
    unsafe_allow_html=True
)
