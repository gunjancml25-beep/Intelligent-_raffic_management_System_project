import streamlit as st
import pandas as pd
import numpy as np
import random

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

import plotly.express as px
import plotly.graph_objects as go

import folium
from streamlit_folium import st_folium


# =========================================================
# PAGE CONFIGURATION
# =========================================================

st.set_page_config(
    page_title="Traffic AI Control Center",
    page_icon="🚦",
    layout="wide"
)


# =========================================================
# DARK THEME / CSS
# =========================================================

st.markdown("""
<style>

.stApp {
    background-color: #07111f;
    color: white;
}

section[data-testid="stSidebar"] {
    background-color: #0b1628;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #38bdf8;
}

.subtitle {
    color: #94a3b8;
    font-size: 16px;
}

.metric-card {
    background: linear-gradient(135deg, #111f35, #172a46);
    padding: 20px;
    border-radius: 15px;
    border: 1px solid #243b5a;
    text-align: center;
}

.metric-title {
    color: #94a3b8;
    font-size: 14px;
}

.metric-value {
    font-size: 32px;
    font-weight: bold;
}

.high {
    color: #ef4444;
}

.medium {
    color: #f59e0b;
}

.low {
    color: #22c55e;
}

.info-box {
    background-color: #101d30;
    border-left: 4px solid #38bdf8;
    padding: 15px;
    border-radius: 8px;
}

</style>
""", unsafe_allow_html=True)


# =========================================================
# TITLE
# =========================================================

st.markdown(
    '<div class="main-title">🚦 Intelligent Traffic Management System</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="subtitle">AI-Based Traffic Risk Heatmap & Police Deployment System</div>',
    unsafe_allow_html=True
)

st.write("")


# =========================================================
# LOCATION DATA
# =========================================================

locations = [
    "Sitabuldi",
    "Hingna Road",
    "Wardha Road",
    "Manish Nagar",
    "Sadar",
    "Medical Square",
    "Cotton Market",
    "Kamptee Road",
    "Civil Lines",
    "Airport Road",
    "Katol Road",
    "Bardi"
]


coordinates = {
    "Sitabuldi": (21.1458, 79.0882),
    "Hingna Road": (21.1100, 78.9800),
    "Wardha Road": (21.1150, 79.0900),
    "Manish Nagar": (21.1050, 79.0800),
    "Sadar": (21.1600, 79.0800),
    "Medical Square": (21.1350, 79.1050),
    "Cotton Market": (21.1500, 79.0950),
    "Kamptee Road": (21.1750, 79.1200),
    "Civil Lines": (21.1550, 79.0650),
    "Airport Road": (21.1000, 79.0500),
    "Katol Road": (21.1800, 79.0600),
    "Bardi": (21.1500, 79.0850)
}


# =========================================================
# GENERATE TRAINING DATA
# =========================================================

@st.cache_data
def create_training_data():

    np.random.seed(42)

    rows = 1500

    traffic = np.random.randint(10, 101, rows)
    accidents = np.random.randint(0, 11, rows)
    road = np.random.randint(10, 101, rows)
    weather = np.random.randint(0, 101, rows)
    cctv = np.random.randint(10, 101, rows)

    # Synthetic target generation for prototype
    score = (
        traffic * 0.30
        + accidents * 7
        + road * 0.15
        + weather * 0.10
        + cctv * 0.15
    )

    risk = np.where(
        score >= 70,
        "HIGH",
        np.where(
            score >= 45,
            "MEDIUM",
            "LOW"
        )
    )

    data = pd.DataFrame({
        "Traffic_Density": traffic,
        "Accidents": accidents,
        "Road_Condition": road,
        "Weather_Impact": weather,
        "CCTV_Activity": cctv,
        "Risk": risk
    })

    return data


training_data = create_training_data()


# =========================================================
# TRAIN MACHINE LEARNING MODEL
# =========================================================

features = [
    "Traffic_Density",
    "Accidents",
    "Road_Condition",
    "Weather_Impact",
    "CCTV_Activity"
]

X = training_data[features]
y = training_data["Risk"]


X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42
)


model = RandomForestClassifier(
    n_estimators=100,
    max_depth=8,
    random_state=42
)

model.fit(
    X_train,
    y_train
)


predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)


# =========================================================
# CURRENT CITY DATA
# =========================================================

if "city_data" not in st.session_state:

    np.random.seed(10)

    st.session_state.city_data = pd.DataFrame({

        "Location": locations,

        "Traffic_Density": np.random.randint(
            35, 101, len(locations)
        ),

        "Accidents": np.random.randint(
            0, 9, len(locations)
        ),

        "Road_Condition": np.random.randint(
            25, 90, len(locations)
        ),

        "Weather_Impact": np.random.randint(
            20, 80, len(locations)
        ),

        "CCTV_Activity": np.random.randint(
            40, 100, len(locations)
        ),

        "Officers": np.random.randint(
            0, 4, len(locations)
        )
    })


city_df = st.session_state.city_data


# =========================================================
# PREDICTION
# =========================================================

city_df["Risk_Level"] = model.predict(
    city_df[features]
)

probabilities = model.predict_proba(
    city_df[features]
)

city_df["Risk_Confidence"] = (
    probabilities.max(axis=1) * 100
).round(1)


risk_score = []

for _, row in city_df.iterrows():

    score = (
        row["Traffic_Density"] * 0.30
        + min(row["Accidents"] * 10, 100) * 0.25
        + row["Road_Condition"] * 0.15
        + row["Weather_Impact"] * 0.10
        + row["CCTV_Activity"] * 0.20
    )

    risk_score.append(
        round(score, 1)
    )


city_df["Risk_Score"] = risk_score


# =========================================================
# SIDEBAR
# =========================================================

st.sidebar.title("🎛️ Control Center")

st.sidebar.markdown(
    "### System Status"
)

st.sidebar.success(
    "🟢 AI SYSTEM ONLINE"
)

st.sidebar.metric(
    "ML Model Accuracy",
    f"{accuracy * 100:.1f}%"
)

st.sidebar.markdown("---")

st.sidebar.markdown(
    "### Navigation"
)

page = st.sidebar.radio(
    "Select Module",
    [
        "🏠 Dashboard",
        "🗺️ Risk Heatmap",
        "🤖 ML Prediction",
        "🚔 Police Deployment",
        "🚨 Dynamic Response",
        "📊 Analytics"
    ]
)


# =========================================================
# DASHBOARD
# =========================================================

if page == "🏠 Dashboard":

    st.subheader("📊 City Traffic Overview")

    high = int(
        (city_df["Risk_Level"] == "HIGH").sum()
    )

    medium = int(
        (city_df["Risk_Level"] == "MEDIUM").sum()
    )

    low = int(
        (city_df["Risk_Level"] == "LOW").sum()
    )

    officers = int(
        city_df["Officers"].sum()
    )

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        st.markdown(
            f"""
            <div class="metric-card">
            <div class="metric-title">🔴 HIGH RISK</div>
            <div class="metric-value high">{high}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c2:
        st.markdown(
            f"""
            <div class="metric-card">
            <div class="metric-title">🟠 MEDIUM RISK</div>
            <div class="metric-value medium">{medium}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c3:
        st.markdown(
            f"""
            <div class="metric-card">
            <div class="metric-title">🟢 LOW RISK</div>
            <div class="metric-value low">{low}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    with c4:
        st.markdown(
            f"""
            <div class="metric-card">
            <div class="metric-title">🚔 OFFICERS</div>
            <div class="metric-value">{officers}</div>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.write("")

    st.subheader("Live Risk Table")

    display_df = city_df[
        [
            "Location",
            "Traffic_Density",
            "Accidents",
            "Road_Condition",
            "Weather_Impact",
            "Risk_Score",
            "Risk_Level",
            "Risk_Confidence"
        ]
    ]

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    st.markdown(
        """
        <div class="info-box">
        <b>How the system works:</b><br>
        Traffic, accident history, road condition, weather
        and CCTV activity are given to the ML model.
        The model predicts the risk level for each location.
        </div>
        """,
        unsafe_allow_html=True
    )


# =========================================================
# HEATMAP
# =========================================================

elif page == "🗺️ Risk Heatmap":

    st.subheader("🗺️ Nagpur Traffic Risk Heatmap")

    traffic_map = folium.Map(
        location=[
            21.1458,
            79.0882
        ],
        zoom_start=12,
        tiles="CartoDB dark_matter"
    )

    colors = {
        "HIGH": "red",
        "MEDIUM": "orange",
        "LOW": "green"
    }

    for _, row in city_df.iterrows():

        lat, lon = coordinates[
            row["Location"]
        ]

        popup = f"""
        <b>{row['Location']}</b><br>
        Risk: {row['Risk_Level']}<br>
        Score: {row['Risk_Score']}<br>
        Traffic: {row['Traffic_Density']}%<br>
        Accidents: {row['Accidents']}
        """

        folium.CircleMarker(
            location=[
                lat,
                lon
            ],
            radius=12,
            color=colors[
                row["Risk_Level"]
            ],
            fill=True,
            fill_color=colors[
                row["Risk_Level"]
            ],
            fill_opacity=0.8,
            popup=popup
        ).add_to(
            traffic_map
        )

    st_folium(
        traffic_map,
        width=1100,
        height=600
    )


# =========================================================
# ML PREDICTION
# =========================================================

elif page == "🤖 ML Prediction":

    st.subheader("🤖 AI Traffic Risk Prediction")

    st.write(
        "Enter traffic conditions to simulate an AI prediction."
    )

    col1, col2 = st.columns(2)

    with col1:

        traffic = st.slider(
            "Traffic Density (%)",
            0,
            100,
            70
        )

        accidents = st.slider(
            "Previous Accidents",
            0,
            10,
            3
        )

        road = st.slider(
            "Road Condition (%)",
            0,
            100,
            60
        )

    with col2:

        weather = st.slider(
            "Weather Impact (%)",
            0,
            100,
            40
        )

        cctv = st.slider(
            "CCTV Activity (%)",
            0,
            100,
            70
        )

    input_data = pd.DataFrame({
        "Traffic_Density": [traffic],
        "Accidents": [accidents],
        "Road_Condition": [road],
        "Weather_Impact": [weather],
        "CCTV_Activity": [cctv]
    })

    if st.button(
        "🔮 PREDICT RISK",
        use_container_width=True
    ):

        prediction = model.predict(
            input_data
        )[0]

        probabilities = model.predict_proba(
            input_data
        )[0]

        confidence = max(
            probabilities
        ) * 100

        st.markdown("---")

        if prediction == "HIGH":
            st.error(
                f"🔴 HIGH RISK — Confidence {confidence:.1f}%"
            )

        elif prediction == "MEDIUM":
            st.warning(
                f"🟠 MEDIUM RISK — Confidence {confidence:.1f}%"
            )

        else:
            st.success(
                f"🟢 LOW RISK — Confidence {confidence:.1f}%"
            )

        st.subheader("Why did the model predict this?")

        importance = model.feature_importances_

        importance_df = pd.DataFrame({
            "Factor": features,
            "Importance": importance
        })

        importance_df = importance_df.sort_values(
            "Importance",
            ascending=True
        )

        fig = px.bar(
            importance_df,
            x="Importance",
            y="Factor",
            orientation="h",
            title="ML Feature Importance"
        )

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )


# =========================================================
# POLICE DEPLOYMENT
# =========================================================

elif page == "🚔 Police Deployment":

    st.subheader("🚔 Intelligent Police Deployment")

    st.write(
        "Locations are ranked according to predicted traffic risk."
    )

    deployment = city_df.sort_values(
        "Risk_Score",
        ascending=False
    ).copy()

    deployment["Recommended_Officers"] = np.where(
        deployment["Risk_Level"] == "HIGH",
        3,
        np.where(
            deployment["Risk_Level"] == "MEDIUM",
            2,
            1
        )
    )

    deployment["Priority"] = range(
        1,
        len(deployment) + 1
    )

    st.dataframe(
        deployment[
            [
                "Priority",
                "Location",
                "Risk_Score",
                "Risk_Level",
                "Officers",
                "Recommended_Officers"
            ]
        ],
        use_container_width=True,
        hide_index=True
    )

    top_location = deployment.iloc[0]

    st.error(
        f"""
        🚨 PRIORITY LOCATION

        {top_location['Location']}

        Risk Score: {top_location['Risk_Score']}
        Risk Level: {top_location['Risk_Level']}

        Recommended Officers:
        {top_location['Recommended_Officers']}
        """
    )


# =========================================================
# DYNAMIC RESPONSE
# =========================================================

elif page == "🚨 Dynamic Response":

    st.subheader("🚨 Dynamic Incident Response")

    st.info(
        "Simulate a sudden traffic incident and observe how "
        "the system updates the risk and deployment recommendation."
    )

    incident_location = st.selectbox(
        "Select Incident Location",
        locations
    )

    if st.button(
        "🚨 SIMULATE INCIDENT",
        use_container_width=True
    ):

        index = city_df[
            city_df["Location"] ==
            incident_location
        ].index[0]

        city_df.loc[
            index,
            "Traffic_Density"
        ] = min(
            100,
            city_df.loc[
                index,
                "Traffic_Density"
            ] + 20
        )

        city_df.loc[
            index,
            "Accidents"
        ] += 1

        city_df.loc[
            index,
            "CCTV_Activity"
        ] = min(
            100,
            city_df.loc[
                index,
                "CCTV_Activity"
            ] + 10
        )

        st.session_state.city_data = city_df

        st.success(
            f"Incident detected at {incident_location}"
        )

        st.warning(
            "Traffic conditions updated. "
            "Risk analysis and police deployment should be recalculated."
        )

        st.rerun()


# =========================================================
# ANALYTICS
# =========================================================

elif page == "📊 Analytics":

    st.subheader("📊 Traffic Analytics")

    tab1, tab2, tab3 = st.tabs(
        [
            "Risk",
            "Traffic",
            "Accidents"
        ]
    )

    with tab1:

        fig = px.bar(
            city_df.sort_values(
                "Risk_Score",
                ascending=False
            ),
            x="Location",
            y="Risk_Score",
            color="Risk_Level",
            title="Risk Score by Location",
            color_discrete_map={
                "HIGH": "#ef4444",
                "MEDIUM": "#f59e0b",
                "LOW": "#22c55e"
            }
        )

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with tab2:

        fig = px.bar(
            city_df.sort_values(
                "Traffic_Density",
                ascending=False
            ),
            x="Location",
            y="Traffic_Density",
            title="Traffic Density"
        )

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    with tab3:

        fig = px.bar(
            city_df.sort_values(
                "Accidents",
                ascending=False
            ),
            x="Location",
            y="Accidents",
            title="Historical Accident Count"
        )

        fig.update_layout(
            template="plotly_dark"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )

    st.subheader("Risk Distribution")

    counts = city_df[
        "Risk_Level"
    ].value_counts()

    fig = px.pie(
        values=counts.values,
        names=counts.index,
        title="Current Risk Distribution",
        color=counts.index,
        color_discrete_map={
            "HIGH": "#ef4444",
            "MEDIUM": "#f59e0b",
            "LOW": "#22c55e"
        }
    )

    fig.update_layout(
        template="plotly_dark"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


# =========================================================
# FOOTER
# =========================================================

st.markdown("---")

st.caption(
    "Hackathon Prototype | Python • Pandas • NumPy • "
    "Scikit-learn • Streamlit • Plotly • Folium"
)
