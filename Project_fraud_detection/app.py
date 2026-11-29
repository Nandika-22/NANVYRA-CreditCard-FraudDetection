
import json
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from xgboost import XGBClassifier


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="NANVYRA | Intelligent Financial Security",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

BASE_DIR = Path(__file__).resolve().parent

NAVY = "#14243D"
BLUE = "#4779D8"
LIGHT_BLUE = "#EAF1FF"
GREEN = "#24A47A"
RED = "#E36B73"
AMBER = "#E9AD4D"
BACKGROUND = "#F4F7FC"


# ============================================================
# 2. GLOBAL DESIGN SYSTEM
# ============================================================

st.html("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700;800&family=Manrope:wght@400;500;600;700;800&display=swap');

:root {
    --navy: #14243D;
    --blue: #4779D8;
    --muted: #8290A5;
    --border: #E7ECF4;
    --background: #F4F7FC;
}

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: var(--background);
    color: var(--navy);
}

header[data-testid="stHeader"] {
    background: transparent;
}

.block-container {
    max-width: 1500px;
    padding-top: 2rem;
    padding-bottom: 2rem;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #101D35;
    border-right: 1px solid #293953;
}

section[data-testid="stSidebar"] > div {
    background: #101D35;
}

section[data-testid="stSidebar"] * {
    color: #EDF3FC;
}

section[data-testid="stSidebar"] .stRadio label {
    font-size: 13px;
    font-weight: 600;
}

section[data-testid="stSidebar"] .stRadio > div {
    gap: 8px;
}

section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label {
    padding: 10px 12px;
    border-radius: 9px;
}

section[data-testid="stSidebar"] .stRadio div[role="radiogroup"] label:hover {
    background: #1D304F;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
    background: #182943;
    border: 1px dashed #52698D;
    border-radius: 12px;
    padding: 10px;
}

section[data-testid="stSidebar"] [data-testid="stFileUploader"] button {
    background: #4779D8;
    color: white;
    border: none;
}

/* Brand */

.brand-logo {
    font-family: 'Manrope', sans-serif;
    font-size: 30px;
    font-weight: 800;
    letter-spacing: 4px;
    color: #FFFFFF;
}

.brand-tagline {
    color: #91A9D1;
    font-size: 9px;
    font-weight: 800;
    letter-spacing: 2px;
    margin-top: 5px;
}

.sidebar-caption {
    color: #91A6C8;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 1.6px;
    margin: 17px 0 10px 0;
}

.sidebar-rule {
    border-top: 1px solid #293953;
    margin: 20px 0;
}

/* Page headings */

.page-title {
    font-family: 'Manrope', sans-serif;
    color: #172943;
    font-size: 29px;
    font-weight: 800;
    margin-bottom: 5px;
}

.page-description {
    color: #8290A5;
    font-size: 13px;
    line-height: 1.7;
    margin-bottom: 25px;
}

.section-title {
    font-family: 'Manrope', sans-serif;
    color: #1A2A43;
    font-size: 17px;
    font-weight: 800;
    margin-bottom: 5px;
}

.section-description {
    color: #8793A7;
    font-size: 12px;
    line-height: 1.6;
    margin-bottom: 15px;
}

/* Cards */

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E7ECF4;
    border-radius: 15px;
    padding: 20px;
    min-height: 128px;
    box-shadow: 0 5px 20px rgba(25, 47, 78, 0.035);
}

.kpi-label {
    color: #8491A5;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: 0.8px;
    text-transform: uppercase;
}

.kpi-value {
    color: #172943;
    font-family: 'Manrope', sans-serif;
    font-size: 27px;
    font-weight: 800;
    margin-top: 12px;
}

.kpi-note {
    color: #9AA5B4;
    font-size: 10px;
    margin-top: 5px;
}

.panel-card {
    background: white;
    border: 1px solid #E7ECF4;
    border-radius: 15px;
    padding: 21px;
    box-shadow: 0 5px 20px rgba(25, 47, 78, 0.035);
}

/* Welcome panel */

.welcome-card {
    background: linear-gradient(135deg, #FFFFFF 0%, #EDF3FF 100%);
    border: 1px solid #E1E9F7;
    border-radius: 20px;
    padding: 55px 35px;
    text-align: center;
    margin-top: 8px;
}

.welcome-icon {
    font-size: 42px;
    margin-bottom: 16px;
}

.welcome-title {
    font-family: 'Manrope', sans-serif;
    color: #172943;
    font-size: 25px;
    font-weight: 800;
    margin-bottom: 14px;
}

.welcome-text {
    color: #75849A;
    font-size: 13px;
    line-height: 1.9;
    max-width: 730px;
    margin: auto;
}

/* Status pills */

.pill {
    display: inline-block;
    padding: 7px 12px;
    border-radius: 30px;
    font-size: 10px;
    font-weight: 800;
    letter-spacing: .4px;
    margin: 5px 5px 0 0;
}

.pill-green {
    background: #E6F6EF;
    color: #16845C;
}

.pill-blue {
    background: #EAF1FF;
    color: #4779D8;
}

.pill-purple {
    background: #F0EDFF;
    color: #7255B5;
}

/* Workflow */

.workflow-item {
    background: #F3F6FC;
    border: 1px solid #E7ECF4;
    border-radius: 12px;
    padding: 18px 10px;
    text-align: center;
    min-height: 120px;
}

.workflow-icon {
    font-size: 25px;
    margin-bottom: 8px;
}

.workflow-title {
    color: #29466D;
    font-size: 11px;
    font-weight: 800;
}

.workflow-caption {
    color: #8996A9;
    font-size: 10px;
    margin-top: 5px;
}

/* Buttons */

.stButton > button,
.stDownloadButton > button {
    background: #4779D8;
    color: white;
    border: 1px solid #4779D8;
    border-radius: 9px;
    font-size: 12px;
    font-weight: 700;
    padding: 9px 17px;
    transition: .2s ease;
}

.stButton > button:hover,
.stDownloadButton > button:hover {
    background: #315FAF;
    border-color: #315FAF;
    color: white;
}

/* Dataframes */

[data-testid="stDataFrame"] {
    border: 1px solid #E7ECF4;
    border-radius: 11px;
    overflow: hidden;
}

/* Inputs */

.stSelectbox label {
    font-size: 12px;
    font-weight: 700;
    color: #53647D;
}

/* Footer */

.footer {
    border-top: 1px solid #E4EAF2;
    margin-top: 45px;
    padding-top: 18px;
    text-align: center;
    color: #98A4B5;
    font-size: 10px;
    letter-spacing: .4px;
}

.footer strong {
    color: #526B94;
}

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}
</style>
""")


# ============================================================
# 3. MODEL LOADING AND VALIDATION
# ============================================================

@st.cache_resource
def load_model():

    model_path = BASE_DIR / "fraud_xgboost.json"
    metadata_path = BASE_DIR / "fraud_metadata.json"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Model file not found: {model_path.name}"
        )

    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Metadata file not found: {metadata_path.name}"
        )

    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)

    required_keys = [
        "feature_names",
        "scaler_mean",
        "scaler_scale",
        "scaler_features"
    ]

    for key in required_keys:
        if key not in metadata:
            raise ValueError(f"Metadata is missing '{key}'.")

    features = metadata["feature_names"]
    means = metadata["scaler_mean"]
    scales = metadata["scaler_scale"]
    scaler_features = metadata["scaler_features"]
    threshold = float(metadata.get("threshold", 0.5))

    if not features or len(features) != len(set(features)):
        raise ValueError("Invalid or duplicate model feature names.")

    if not 0 <= threshold <= 1:
        raise ValueError("Classification threshold must be between 0 and 1.")

    if not (
        len(means) == len(scales) == len(scaler_features)
    ):
        raise ValueError("Scaler metadata dimensions do not match.")

    if any(float(value) == 0 for value in scales):
        raise ValueError("Scaler contains a zero scale value.")

    if not set(scaler_features).issubset(set(features)):
        raise ValueError("Scaler features are not part of model features.")

    model = XGBClassifier()
    model.load_model(str(model_path))

    return model, metadata


try:
    model, metadata = load_model()

except Exception as error:
    st.error(f"NANVYRA could not load its model: {error}")
    st.stop()


FEATURES = metadata["feature_names"]
THRESHOLD = float(metadata.get("threshold", 0.5))
SCALER_MEAN = metadata["scaler_mean"]
SCALER_SCALE = metadata["scaler_scale"]
SCALER_FEATURES = metadata["scaler_features"]


# ============================================================
# 4. REUSABLE UI FUNCTIONS
# ============================================================

def page_header(title, description):

    st.html(f"""
        <div class="page-title">{title}</div>
        <div class="page-description">{description}</div>
    """)


def section_header(title, description=""):

    st.html(f"""
        <div class="section-title">{title}</div>
        <div class="section-description">{description}</div>
    """)


def kpi(label, value, note):

    st.html(f"""
        <div class="kpi-card">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-note">{note}</div>
        </div>
    """)


def welcome_screen():

    st.html("""
        <div class="welcome-card">
            <div class="welcome-icon">🛡️</div>

            <div class="welcome-title">
                Your financial security workspace
            </div>

            <div class="welcome-text">
                Welcome to NANVYRA — Next-Generation AI Risk &
                Vigilance Analytics, an intelligent financial security
                platform designed to identify potentially fraudulent
                credit card transactions using machine learning.

                <br><br>

                Upload your transaction CSV using the Data Center
                section in the sidebar. NANVYRA will analyze your
                transactions using its trained XGBoost model and
                present risk scores, classifications and interactive
                analytics here.
            </div>
        </div>
    """)


def footer():

    st.html("""
        <div class="footer">
            NANVYRA &nbsp; | &nbsp; INTELLIGENT FINANCIAL SECURITY
            <br><br>
            Developed by <strong>Nandika R</strong>
            &nbsp; • &nbsp; Powered by Machine Learning
        </div>
    """)


def make_report(data):

    report = data[
        ["Transaction ID", "Risk Score", "Risk Level", "Status"]
    ].copy()

    report["Risk Score"] = report["Risk Score"].round(2)

    return report


def show_table(data, height=400):

    report = make_report(data)

    st.dataframe(
        report,
        use_container_width=True,
        hide_index=True,
        height=height,
        column_config={
            "Transaction ID": st.column_config.TextColumn(
                "Transaction ID"
            ),
            "Risk Score": st.column_config.ProgressColumn(
                "Risk Score",
                format="%.2f%%",
                min_value=0,
                max_value=100
            ),
            "Risk Level": st.column_config.TextColumn(
                "Risk Level"
            ),
            "Status": st.column_config.TextColumn(
                "Status"
            )
        }
    )


# ============================================================
# 5. SIDEBAR
# ============================================================

with st.sidebar:

    st.html("""
        <div style="padding:12px 4px 20px 4px;">
            <div class="brand-logo">NANVYRA</div>
            <div class="brand-tagline">
                INTELLIGENT FINANCIAL SECURITY
            </div>
        </div>

        <div class="sidebar-rule"></div>
        <div class="sidebar-caption">NAVIGATION</div>
    """)

    page = st.radio(
        "Navigation",
        [
            "Overview",
            "Transactions",
            "Risk Analytics",
            "Model Insights"
        ],
        format_func=lambda x: {
            "Overview": "◈   Overview",
            "Transactions": "▤   Transactions",
            "Risk Analytics": "⌁   Risk Analytics",
            "Model Insights": "◉   Model Insights"
        }[x],
        label_visibility="collapsed"
    )

    st.html("""
        <div class="sidebar-rule"></div>
        <div class="sidebar-caption">DATA CENTER</div>
    """)

    uploaded_file = st.file_uploader(
        "Upload transaction CSV",
        type=["csv"],
        help="Upload a CSV containing all required model features."
    )

    st.html("""
        <div class="sidebar-rule"></div>
        <div class="sidebar-caption">RISK CLASSIFICATION</div>

        <div style="font-size:12px;line-height:2.3;">
            <span style="color:#F07880;">●</span> High Risk<br>
            <span style="color:#F2BB60;">●</span> Medium Risk<br>
            <span style="color:#59C69A;">●</span> Low Risk
        </div>

        <div class="sidebar-rule"></div>

        <div style="font-size:10px;color:#91A6C8;line-height:1.9;">
            MODEL STATUS<br>
            <span style="color:#65D6A3;font-weight:800;">
                ● OPERATIONAL
            </span>
            <br><br>
            ALGORITHM<br>
            XGBoost Classifier
        </div>
    """)


# ============================================================
# 6. PROCESS TRANSACTIONS
# ============================================================

if uploaded_file is not None:

    try:

        raw_data = pd.read_csv(uploaded_file)

        input_data = raw_data.drop(
            columns=["Class", "Transaction ID"],
            errors="ignore"
        ).copy()

        missing = [
            feature for feature in FEATURES
            if feature not in input_data.columns
        ]

        if missing:
            st.error(
                "Required model features are missing: "
                + ", ".join(missing)
            )
            st.stop()

        input_data = input_data[FEATURES].copy()

        for column in FEATURES:
            input_data[column] = pd.to_numeric(
                input_data[column],
                errors="coerce"
            )

        input_data = input_data.replace(
            [np.inf, -np.inf],
            np.nan
        ).fillna(0)

        for i, column in enumerate(SCALER_FEATURES):

            input_data[column] = (
                input_data[column] - float(SCALER_MEAN[i])
            ) / float(SCALER_SCALE[i])

        probabilities = model.predict_proba(input_data)[:, 1]

        predictions = (
            probabilities >= THRESHOLD
        ).astype(int)

        result = pd.DataFrame({
            "Transaction ID": [
                f"TXN-{i:05d}"
                for i in range(1, len(input_data) + 1)
            ],
            "Risk Score": probabilities * 100,
            "Prediction": predictions
        })

        result["Risk Level"] = np.select(
            [
                result["Risk Score"] >= 80,
                result["Risk Score"] >= THRESHOLD * 100
            ],
            [
                "High",
                "Medium"
            ],
            default="Low"
        )

        result["Status"] = np.where(
            predictions == 1,
            "Flagged",
            "Normal"
        )

        st.session_state["nanvyra_data"] = result

    except Exception as error:
        st.error(f"Transaction analysis failed: {error}")
        st.stop()


data = st.session_state.get("nanvyra_data")

if data is not None and data.empty:
    data = None


# ============================================================
# 7. OVERVIEW
# ============================================================

if page == "Overview":

    page_header(
        "Financial Security Overview",
        "Your centralized intelligence workspace for transaction monitoring and fraud risk detection."
    )

    if data is None:

        welcome_screen()
        footer()
        st.stop()

    total = len(data)
    flagged = int((data["Prediction"] == 1).sum())
    normal = total - flagged
    high = int((data["Risk Level"] == "High").sum())

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        kpi("Total Transactions", f"{total:,}", "Transactions analyzed")

    with c2:
        kpi("Flagged Transactions", f"{flagged:,}", "Predicted potential fraud")

    with c3:
        kpi("Normal Transactions", f"{normal:,}", "Below decision threshold")

    with c4:
        kpi("High Risk", f"{high:,}", "Risk score of 80% or above")

    st.write("")

    section_header(
        "Transaction Intelligence",
        "A quick view of the analyzed transaction records."
    )

    show_table(data.head(12), height=350)

    st.write("")

    left, right = st.columns(2)

    with left:

        section_header(
            "Risk Distribution",
            "Breakdown of transactions by risk category."
        )

        counts = (
            data["Risk Level"]
            .value_counts()
            .reindex(["High", "Medium", "Low"], fill_value=0)
            .rename_axis("Risk Level")
            .reset_index(name="Transactions")
        )

        fig = px.pie(
            counts,
            names="Risk Level",
            values="Transactions",
            hole=0.68,
            color="Risk Level",
            color_discrete_map={
                "High": RED,
                "Medium": AMBER,
                "Low": GREEN
            }
        )

        fig.update_layout(
            height=330,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            legend=dict(orientation="h", y=-0.12)
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        section_header(
            "Risk Score Analysis",
            "Distribution of model-generated fraud probability scores."
        )

        fig = px.histogram(
            data,
            x="Risk Score",
            nbins=25,
            color_discrete_sequence=[BLUE]
        )

        fig.update_layout(
            height=330,
            margin=dict(t=10, b=10, l=10, r=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Risk Score (%)",
            yaxis_title="Transactions"
        )

        st.plotly_chart(fig, use_container_width=True)

    section_header(
        "Download Intelligence Report",
        "Export a concise summary of analyzed transactions."
    )

    st.download_button(
        "Download Transaction Summary",
        data=make_report(data).to_csv(index=False).encode("utf-8"),
        file_name="NANVYRA_Transaction_Summary.csv",
        mime="text/csv"
    )


# ============================================================
# 8. TRANSACTIONS
# ============================================================

elif page == "Transactions":

    page_header(
        "Transaction Intelligence",
        "Explore, filter and inspect individual transaction classifications."
    )

    if data is None:
        welcome_screen()
        footer()
        st.stop()

    c1, c2 = st.columns(2)

    with c1:
        risk_filter = st.selectbox(
            "Risk Level",
            ["All", "High", "Medium", "Low"]
        )

    with c2:
        status_filter = st.selectbox(
            "Transaction Status",
            ["All", "Flagged", "Normal"]
        )

    filtered = data.copy()

    if risk_filter != "All":
        filtered = filtered[
            filtered["Risk Level"] == risk_filter
        ]

    if status_filter != "All":
        filtered = filtered[
            filtered["Status"] == status_filter
        ]

    st.write("")

    section_header(
        "Transaction Records",
        f"{len(filtered):,} transactions match your selected filters."
    )

    if filtered.empty:

        st.info("No transactions match the selected filters.")

    else:

        show_table(filtered, height=420)

        st.write("")

        section_header(
            "Transaction Inspection",
            "Choose a transaction to view its risk assessment."
        )

        transaction_id = st.selectbox(
            "Transaction ID",
            filtered["Transaction ID"].tolist()
        )

        selected = filtered[
            filtered["Transaction ID"] == transaction_id
        ].iloc[0]

        a, b, c = st.columns(3)

        with a:
            kpi(
                "Risk Score",
                f"{selected['Risk Score']:.2f}%",
                "Predicted fraud probability"
            )

        with b:
            kpi(
                "Risk Classification",
                selected["Risk Level"],
                "Assigned risk category"
            )

        with c:
            kpi(
                "Transaction Status",
                selected["Status"],
                "Model prediction"
            )

        st.write("")

        st.download_button(
            "Export Filtered Transactions",
            data=make_report(filtered).to_csv(
                index=False
            ).encode("utf-8"),
            file_name="NANVYRA_Filtered_Transactions.csv",
            mime="text/csv"
        )


# ============================================================
# 9. RISK ANALYTICS
# ============================================================

elif page == "Risk Analytics":

    page_header(
        "Risk Analytics",
        "Explore fraud probability patterns and transaction risk distribution."
    )

    if data is None:
        welcome_screen()
        footer()
        st.stop()

    total = len(data)

    high = int((data["Risk Level"] == "High").sum())
    medium = int((data["Risk Level"] == "Medium").sum())
    low = int((data["Risk Level"] == "Low").sum())

    c1, c2, c3 = st.columns(3)

    with c1:
        kpi("High Risk", f"{high:,}", f"{high / total * 100:.2f}% of records")

    with c2:
        kpi("Medium Risk", f"{medium:,}", f"{medium / total * 100:.2f}% of records")

    with c3:
        kpi("Low Risk", f"{low:,}", f"{low / total * 100:.2f}% of records")

    st.write("")

    left, right = st.columns(2)

    with left:

        section_header(
            "Risk Category Breakdown",
            "Transaction volume across risk categories."
        )

        chart_data = pd.DataFrame({
            "Risk Level": ["High", "Medium", "Low"],
            "Transactions": [high, medium, low]
        })

        fig = px.bar(
            chart_data,
            x="Risk Level",
            y="Transactions",
            color="Risk Level",
            text="Transactions",
            color_discrete_map={
                "High": RED,
                "Medium": AMBER,
                "Low": GREEN
            }
        )

        fig.update_layout(
            height=360,
            showlegend=False,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)"
        )

        st.plotly_chart(fig, use_container_width=True)

    with right:

        section_header(
            "Fraud Probability Distribution",
            "Model probability scores compared with the classification threshold."
        )

        fig = px.histogram(
            data,
            x="Risk Score",
            nbins=30,
            color_discrete_sequence=[BLUE]
        )

        fig.add_vline(
            x=THRESHOLD * 100,
            line_dash="dash",
            line_color=RED,
            annotation_text="Decision Threshold"
        )

        fig.update_layout(
            height=360,
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            xaxis_title="Fraud Probability (%)",
            yaxis_title="Transactions"
        )

        st.plotly_chart(fig, use_container_width=True)

    st.write("")

    section_header(
        "Highest Risk Transactions",
        "The ten transactions with the highest predicted fraud probability."
    )

    top = data.nlargest(10, "Risk Score")

    show_table(top, height=380)


# ============================================================
# 10. MODEL INSIGHTS
# ============================================================

elif page == "Model Insights":

    page_header(
        "Model Intelligence",
        "Technical overview of the machine learning engine powering NANVYRA."
    )

    st.html("""
        <div class="panel-card">
            <div class="section-title">
                XGBoost Classification Engine
            </div>

            <div class="section-description">
                Gradient-boosted decision trees for transaction fraud classification.
            </div>

            <span class="pill pill-green">MODEL LOADED</span>
            <span class="pill pill-blue">XGBOOST</span>
            <span class="pill pill-purple">SUPERVISED LEARNING</span>
        </div>
    """)

    st.write("")

    c1, c2, c3 = st.columns(3)

    with c1:
        kpi("Algorithm", "XGBoost", "Gradient boosting classifier")

    with c2:
        kpi("Decision Threshold", f"{THRESHOLD * 100:.0f}%", "Saved model threshold")

    with c3:
        kpi("Input Features", f"{len(FEATURES)}", "Required model features")

    st.write("")

    section_header(
        "Prediction Workflow",
        "The transaction analysis process used by NANVYRA."
    )

    workflow = st.columns(4)

    workflow_data = [
        ("📂", "CSV INPUT", "Transaction data"),
        ("⚙️", "PREPROCESSING", "Feature preparation"),
        ("🧠", "XGBOOST", "Fraud prediction"),
        ("📊", "RISK OUTPUT", "Score and classification")
    ]

    for column, item in zip(workflow, workflow_data):

        with column:

            st.html(f"""
                <div class="workflow-item">
                    <div class="workflow-icon">{item[0]}</div>
                    <div class="workflow-title">{item[1]}</div>
                    <div class="workflow-caption">{item[2]}</div>
                </div>
            """)

    st.write("")

    with st.expander("View Required Model Features"):

        st.write(
            "The uploaded CSV must contain these features:"
        )

        st.dataframe(
            pd.DataFrame({"Required Feature": FEATURES}),
            use_container_width=True,
            hide_index=True,
            height=350
        )

    with st.expander("View Preprocessing Configuration"):

        st.write("Standardized features:", SCALER_FEATURES)
        st.write("Scaler means:", SCALER_MEAN)
        st.write("Scaler scales:", SCALER_SCALE)

    st.write("")

    section_header(
        "Technology Stack",
        "The technologies used to develop the NANVYRA platform."
    )

    t1, t2, t3, t4 = st.columns(4)

    with t1:
        kpi("Language", "Python", "Core development")

    with t2:
        kpi("ML Framework", "XGBoost", "Fraud classification")

    with t3:
        kpi("Interface", "Streamlit", "Interactive dashboard")

    with t4:
        kpi("Visualization", "Plotly", "Analytics and charts")


# ============================================================
# 11. FOOTER
# ============================================================

footer()
