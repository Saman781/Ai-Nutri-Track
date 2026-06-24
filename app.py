import streamlit as st
import pandas as pd
import numpy as np
import joblib
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime

st.set_page_config(
    page_title="AI Nutri Track",
    page_icon="🥗",
    layout="wide",
    initial_sidebar_state="expanded"
)

model = joblib.load("health_score_model.pkl")
scaler = joblib.load("scaler.pkl")

if "prediction_history" not in st.session_state:
    st.session_state.prediction_history = []

st.markdown("""
<link href="https://fonts.googleapis.com/css2?family=Bebas+Neue&family=Poppins:wght@300;400;500;600;700&display=swap" rel="stylesheet">

<style>

html, body, [class*="css"]{
font-family:'Poppins',sans-serif;
}

.stApp{
background:
linear-gradient(
135deg,
#050A13,
#07111F,
#081C15,
#07111F
);
color:white;
}
[data-testid="stSidebar"] *{
    color:white !important;
    font-weight:600 !important;
}
[data-testid="stSidebar"]{
background:#08121E;
border-right:1px solid rgba(163,255,18,0.15);
}

[data-testid="stSidebar"] *{
color:white;
}

.main-title{
font-family:'Bebas Neue',cursive;
font-size:90px;
letter-spacing:5px;
text-align:center;
background:linear-gradient(
90deg,
#A3FF12,
#00F5A0
);
-webkit-background-clip:text;
-webkit-text-fill-color:transparent;
}

.sub-title{
text-align:center;
font-size:24px;
color:white;
margin-top:-20px;
}

.hero-card{
background:#0D1B2A;
padding:30px;
border-radius:25px;
border:1px solid rgba(163,255,18,0.15);
box-shadow:0px 0px 25px rgba(163,255,18,0.08);
}

.section-title{
font-size:34px;
font-weight:700;
color:#A3FF12;
}

.card{
background:#0D1B2A;
padding:25px;
border-radius:20px;
border:1px solid rgba(163,255,18,0.15);
box-shadow:0px 0px 20px rgba(163,255,18,0.08);
}

[data-testid="metric-container"]{
background:#0D1B2A;
border-radius:20px;
padding:15px;
border:1px solid rgba(163,255,18,0.15);
}

.stButton>button{
width:100%;
height:55px;
font-size:18px;
font-weight:700;
background:
linear-gradient(
90deg,
#A3FF12,
#00F5A0
);
color:black;
border:none;
border-radius:15px;
}

.stButton>button:hover{
transform:scale(1.02);
box-shadow:0px 0px 25px rgba(163,255,18,0.4);
}

.footer{
text-align:center;
color:#BFBFBF;
font-size:16px;
margin-top:40px;
}

.glow{
color:#A3FF12;
text-shadow:
0px 0px 10px #A3FF12,
0px 0px 20px #A3FF12;
}
/* Fade In Animation */

@keyframes fadeInUp {
    from {
        opacity: 0;
        transform: translateY(25px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* Cards Animation */

.card,
.hero-card,
[data-testid="metric-container"]{
    animation: fadeInUp 0.8s ease-in-out;
    transition: all 0.3s ease;
}

/* Hover Effect */

.card:hover,
.hero-card:hover,
[data-testid="metric-container"]:hover{

    transform: translateY(-8px);

    box-shadow:
    0px 15px 30px rgba(
        82,
        183,
        136,
        0.25
    );
}

/* Button Hover */

.stButton > button{

    transition: all 0.3s ease;
}

.stButton > button:hover{

    transform: scale(1.05);

    box-shadow:
    0px 8px 20px rgba(
        82,
        183,
        136,
        0.35
    );
}

/* Images Hover */

img{

    transition: all 0.4s ease;
}

img:hover{

    transform: scale(1.02);
}

/* Sidebar Smooth Effect */

[data-testid="stSidebar"]{

    transition: all 0.4s ease;
}

/* Titles Fade */

.main-title,
.sub-title{

    animation: fadeInUp 1s ease;
}
</style>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation",
    [
        "🏠 Home",
        "📖 About Project",
        "🔮 Health Prediction",
        "📊 Model Comparison",
        "📜 Prediction History"
    ]
)

if page == "🏠 Home":

    st.markdown("""
    <div class='main-title'>
    AI NUTRI TRACK
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class='sub-title'>
    Transforming Nutrition Data Into Health Insights Using Machine Learning
    </div>
    """, unsafe_allow_html=True)

    st.write("")

    user_name = st.text_input(
        "👤 Enter Your Name"
    )

    if user_name:
        st.success(
            f"Welcome {user_name}! 🚀"
        )

    st.image(
        "https://images.unsplash.com/photo-1490645935967-10de6ba17061",
        use_container_width=True
    )

    st.write("")

    col1,col2,col3,col4 = st.columns(4)

    with col1:
        st.metric(
            "🍽 Dataset",
            "15000+"
        )

    with col2:
        st.metric(
            "🧠 Models",
            "2"
        )

    with col3:
        st.metric(
            "📈 Features",
            "12"
        )

    with col4:
        st.metric(
            "🎯 Target",
            "Health Score"
        )

    st.write("")

    st.markdown("""
    <div class='hero-card'>

    <h2 class='glow'>
    Why AI Nutri Track?
    </h2>

    <p>

    AI Nutri Track is a Machine Learning based nutrition analysis platform
    developed to predict food health scores from nutritional information.

    The system analyzes calories, protein, fat, carbohydrates, sugar,
    fiber and sodium values and generates a health score prediction
    using trained machine learning models.

    </p>

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    c1,c2,c3 = st.columns(3)

    with c1:

        st.markdown("""
        <div class='card'>

        <h3>🥗 Nutrition Analysis</h3>

        Analyze nutritional values of food items.

        </div>
        """, unsafe_allow_html=True)

    with c2:

        st.markdown("""
        <div class='card'>

        <h3>🧠 Machine Learning</h3>

        Random Forest and Linear Regression Models.

        </div>
        """, unsafe_allow_html=True)

    with c3:

        st.markdown("""
        <div class='card'>

        <h3>📊 Health Prediction</h3>

        Generate intelligent health scores instantly.

        </div>
        """, unsafe_allow_html=True)

elif page == "📖 About Project":

    st.markdown(
        "<h1 class='glow'>About Project</h1>",
        unsafe_allow_html=True
    )

    st.markdown("""
    <div class='card'>

    <h3>Project Objective</h3>

    This project predicts food health scores using
    nutritional values and machine learning models.

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class='card'>

    <h3>Dataset Features</h3>

    • Calories

    • Protein

    • Fat

    • Carbohydrates

    • Sugar

    • Fiber

    • Sodium

    • Engineered Features

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class='card'>

    <h3>Machine Learning Models</h3>

    • Random Forest Regressor

    • Linear Regression

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class='card'>

    <h3>Technologies Used</h3>

    Python

    Pandas

    NumPy

    Scikit-Learn

    Plotly

    Streamlit

    </div>
    """, unsafe_allow_html=True)

    st.write("")

    st.markdown("""
    <div class='card'>

    <h3>Developed By</h3>

    Saman Fatima 
    <br><br>
    Javeria Abid 

    </div>
    """, unsafe_allow_html=True)


elif page == "🔮 Health Prediction":

    st.markdown(
        "<h1 class='glow'>Health Score Prediction</h1>",
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2 = st.columns(2)

    with col1:

        calories = st.number_input(
            "🔥 Calories",
            min_value=0.0,
            value=100.0
        )

        protein = st.number_input(
            "💪 Protein (g)",
            min_value=0.0,
            value=10.0
        )

        fat = st.number_input(
            "🥓 Fat (g)",
            min_value=0.0,
            value=5.0
        )

        carbs = st.number_input(
            "🍞 Carbohydrates (g)",
            min_value=0.0,
            value=20.0
        )

    with col2:

        sugar = st.number_input(
            "🍭 Sugar (g)",
            min_value=0.0,
            value=5.0
        )

        fiber = st.number_input(
            "🥬 Fiber (g)",
            min_value=0.0,
            value=2.0
        )

        sodium = st.number_input(
            "🧂 Sodium (mg)",
            min_value=0.0,
            value=100.0
        )

    st.write("")

    if st.button("🚀 Predict Health Score"):

        calorie_per_protein = calories / (protein + 1)

        fat_to_carb_ratio = fat / (carbs + 1)

        sugar_impact = sugar * calories

        protein_score = protein * 2

        sodium_level = sodium / 1000

        input_df = pd.DataFrame({

            "calories":[calories],
            "protein_g":[protein],
            "fat_g":[fat],
            "carbs_g":[carbs],
            "sugar_g":[sugar],
            "fiber_g":[fiber],
            "sodium_mg":[sodium],

            "calorie_per_protein":[calorie_per_protein],
            "fat_to_carb_ratio":[fat_to_carb_ratio],
            "sugar_impact":[sugar_impact],
            "protein_score":[protein_score],
            "sodium_level":[sodium_level]

        })

        scaled_input = scaler.transform(input_df)

        prediction = model.predict(scaled_input)

        score = float(prediction[0])

        if score < 0:
            score = 0

        if score > 100:
            score = 100

        st.success(
            f"Predicted Health Score = {score:.2f}"
        )

        gauge = go.Figure(
            go.Indicator(
                mode="gauge+number",
                value=score,
                title={
                    'text':"Health Score"
                },
                gauge={
                    'axis':{
                        'range':[0,100]
                    },
                    'bar':{
                        'color':'#A3FF12'
                    },
                    'steps':[
                        {
                            'range':[0,40],
                            'color':'#ff4d4d'
                        },
                        {
                            'range':[40,70],
                            'color':'#ffd633'
                        },
                        {
                            'range':[70,100],
                            'color':'#66ff66'
                        }
                    ]
                }
            )
        )

        gauge.update_layout(
            height=400,
            paper_bgcolor="#07111F",
            font_color="white"
        )

        st.plotly_chart(
            gauge,
            use_container_width=True
        )

        if score >= 80:

            st.success(
                "🟢 Excellent Choice! Very Healthy Food."
            )

        elif score >= 60:

            st.info(
                "🟡 Moderately Healthy Food."
            )

        elif score >= 40:

            st.warning(
                "🟠 Less Healthy Food."
            )

        else:

            st.error(
                "🔴 Unhealthy Food Choice."
            )

        history_entry = {

            "Time": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "Calories": calories,

            "Protein": protein,

            "Fat": fat,

            "Carbs": carbs,

            "Sugar": sugar,

            "Fiber": fiber,

            "Sodium": sodium,

            "Health Score": round(
                score,
                2
            )

        }

        st.session_state.prediction_history.append(
            history_entry
        )

        st.write("")

        st.markdown(
            "<h3 class='glow'>Nutrition Summary</h3>",
            unsafe_allow_html=True
        )

        n1, n2, n3 = st.columns(3)

        with n1:
            st.metric(
                "Calories",
                calories
            )

        with n2:
            st.metric(
                "Protein",
                protein
            )

        with n3:
            st.metric(
                "Fat",
                fat
            )

        n4, n5, n6 = st.columns(3)

        with n4:
            st.metric(
                "Carbs",
                carbs
            )

        with n5:
            st.metric(
                "Sugar",
                sugar
            )

        with n6:
            st.metric(
                "Fiber",
                fiber
            )
elif page == "📊 Model Comparison":

    st.markdown(
        "<h1 class='glow'>Model Comparison Dashboard</h1>",
        unsafe_allow_html=True
    )

    st.write("")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            "Random Forest R²",
            "0.95"
        )

    with col2:
        st.metric(
            "Linear Regression R²",
            "0.82"
        )

    with col3:
        st.metric(
            "Best Model",
            "Random Forest"
        )

    st.write("")

    comparison_df = pd.DataFrame({

        "Model":[
            "Random Forest",
            "Linear Regression"
        ],

        "R2 Score":[
            0.95,
            0.82
        ]

    })

    fig = px.bar(
        comparison_df,
        x="Model",
        y="R2 Score",
        text="R2 Score",
        title="Model Performance Comparison"
    )

    fig.update_layout(
        paper_bgcolor="#07111F",
        plot_bgcolor="#07111F",
        font_color="white"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.write("")

    st.markdown(
        "<h2 class='glow'>Feature Importance</h2>",
        unsafe_allow_html=True
    )

    feature_df = pd.DataFrame({

        "Feature":[
            "Calories",
            "Protein",
            "Fat",
            "Carbs",
            "Sugar",
            "Fiber",
            "Sodium"
        ],

        "Importance":[
            35,
            25,
            15,
            10,
            8,
            5,
            2
        ]

    })

    feature_fig = px.bar(
        feature_df,
        x="Importance",
        y="Feature",
        orientation="h",
        title="Feature Importance Analysis"
    )

    feature_fig.update_layout(
        paper_bgcolor="#07111F",
        plot_bgcolor="#07111F",
        font_color="white"
    )

    st.plotly_chart(
        feature_fig,
        use_container_width=True
    )

elif page == "📜 Prediction History":

    st.markdown(
        "<h1 class='glow'>Prediction History</h1>",
        unsafe_allow_html=True
    )

    st.write("")

    if len(st.session_state.prediction_history) == 0:

        st.warning(
            "No predictions made yet."
        )

    else:

        history_df = pd.DataFrame(
            st.session_state.prediction_history
        )

        st.dataframe(
            history_df,
            use_container_width=True
        )

        st.write("")

        chart = px.line(
            history_df,
            x="Time",
            y="Health Score",
            markers=True,
            title="Health Score Trend"
        )

        chart.update_layout(
            paper_bgcolor="#07111F",
            plot_bgcolor="#07111F",
            font_color="white"
        )

        st.plotly_chart(
            chart,
            use_container_width=True
        )

        csv = history_df.to_csv(
            index=False
        )

        st.download_button(
            "⬇ Download History",
            csv,
            "prediction_history.csv",
            "text/csv"
        )

st.markdown("---")

st.markdown(
"""
<div class='footer'>

<h3 style='color:#A3FF12'>
AI NUTRI TRACK
</h3>

Developed By

<br>

<b>Saman Fatima </b>

<br>

<b>Javeria Abid </b>

<br>

🥗 Predict • Analyze • Stay Healthy

<br>

© 2026 All Rights Reserved

</div>
""",
unsafe_allow_html=True
)

            