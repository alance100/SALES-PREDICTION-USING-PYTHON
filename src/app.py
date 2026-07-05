"""
Streamlit Web Dashboard for Sales Prediction
Provides interactive data exploration, dynamic model training, regression diagnostic plots,
and real-time sales forecasting with a premium custom styled UI.
"""

import os
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import statsmodels.api as sm

# Import local pipeline
from model import load_data, check_missing_values, split_dataset, train_statsmodels_ols, evaluate_predictions, run_prediction

# Set page configuration
st.set_page_config(
    page_title="Sales Forecaster & Analytics",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling using CSS injection
st.markdown("""
    <style>
    /* Google Fonts import */
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&display=swap');
    
    * {
        font-family: 'Plus Jakarta Sans', sans-serif;
    }
    
    h1, h2, h3, .title-text {
        font-family: 'Outfit', sans-serif;
        font-weight: 700;
    }
    
    /* Title Gradient */
    .gradient-text {
        background: linear-gradient(135deg, #FF6B6B 0%, #FF8E53 50%, #4D96FF 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-size: 3rem;
        font-weight: 800;
        margin-bottom: 10px;
    }
    
    .subtitle-text {
        color: #8A92A6;
        font-size: 1.1rem;
        margin-bottom: 30px;
    }
    
    /* Glassmorphism Metric Cards */
    .dashboard-card {
        background: rgba(255, 255, 255, 0.05);
        border: 1px solid rgba(255, 255, 255, 0.1);
        border-radius: 16px;
        padding: 24px;
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.2);
        backdrop-filter: blur(8px);
        -webkit-backdrop-filter: blur(8px);
        margin-bottom: 20px;
        transition: transform 0.3s ease;
    }
    
    .dashboard-card:hover {
        transform: translateY(-5px);
        border-color: rgba(77, 150, 255, 0.4);
    }
    
    .card-label {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 1px;
        color: #8A92A6;
        margin-bottom: 8px;
        font-weight: 600;
    }
    
    .card-val {
        font-size: 2.2rem;
        font-weight: 700;
        color: #FFFFFF;
        line-height: 1.2;
    }
    
    /* Custom forecast results card */
    .forecast-card {
        background: linear-gradient(135deg, rgba(77, 150, 255, 0.15) 0%, rgba(162, 89, 255, 0.15) 100%);
        border: 1px solid rgba(77, 150, 255, 0.3);
        border-radius: 20px;
        padding: 30px;
        text-align: center;
        margin-top: 20px;
        box-shadow: 0 10px 40px rgba(77, 150, 255, 0.15);
    }
    
    .forecast-label {
        font-size: 1.1rem;
        color: #A5C9FF;
        text-transform: uppercase;
        letter-spacing: 1.5px;
        margin-bottom: 10px;
        font-weight: 600;
    }
    
    .forecast-val {
        font-size: 3.5rem;
        font-weight: 800;
        background: linear-gradient(90deg, #4D96FF, #A259FF);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-shadow: 0 4px 20px rgba(77, 150, 255, 0.2);
    }
    
    /* Code block container tweaks */
    .stCodeBlock {
        border-radius: 12px;
        overflow: hidden;
    }
    
    /* Tab formatting */
    .stTabs [data-baseweb="tab-list"] {
        gap: 24px;
    }
    
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        font-size: 1.1rem;
        font-weight: 600;
        background-color: transparent;
        border-radius: 8px;
        padding: 0 16px;
    }
    
    .stTabs [aria-selected="true"] {
        background-color: rgba(77, 150, 255, 0.1) !important;
        color: #4D96FF !important;
    }
    </style>
""", unsafe_allow_html=True)

# Find data path
base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
data_path = os.path.join(base_dir, "data", "advertising.csv")

# Load data (cached for performance)
@st.cache_data
def get_dataset(path: str) -> pd.DataFrame:
    return load_data(path)

try:
    df = get_dataset(data_path)
except Exception:
    fallback_path = r"C:\Users\Alance Tanwar\Downloads\advertising.csv"
    df = get_dataset(fallback_path)

# Sidebar layout
st.sidebar.markdown("""
    <div style='text-align: center; margin-bottom: 20px;'>
        <h2 style='color: #4D96FF; margin: 0;'>Settings Panel</h2>
        <p style='color: #8A92A6; font-size: 0.9rem;'>Configure modeling parameters</p>
    </div>
""", unsafe_allow_html=True)

st.sidebar.subheader("🎯 Target Variable")
target_var = st.sidebar.selectbox("Predict target", ["Sales"], index=0, disabled=True)

st.sidebar.subheader("📊 Predictor Features")
use_tv = st.sidebar.checkbox("TV Budget", value=True)
use_radio = st.sidebar.checkbox("Radio Budget", value=False)
use_newspaper = st.sidebar.checkbox("Newspaper Budget", value=False)

predictors = []
if use_tv: predictors.append("TV")
if use_radio: predictors.append("Radio")
if use_newspaper: predictors.append("Newspaper")

st.sidebar.subheader("⚙️ Split & Run Configurations")
train_pct = st.sidebar.slider("Training Set Ratio (%)", min_value=50, max_value=90, value=70, step=5)
rand_state = st.sidebar.number_input("Random Seed (State)", min_value=0, max_value=1000, value=100)

# Header Section
st.markdown("<h1 class='gradient-text'>Sales Forecaster & Analytics</h1>", unsafe_allow_html=True)
st.markdown("<p class='subtitle-text'>Analyze advertising campaign expenditure across channels (TV, Radio, Newspaper) and leverage machine learning to predict customer demand.</p>", unsafe_allow_html=True)

# Validation of predictors selection
if not predictors:
    st.error("⚠️ Please select at least one predictor feature in the sidebarSettings Panel to train models.")
    st.stop()

# Train test split on the fly based on sidebar settings
X_train, X_test, y_train, y_test = split_dataset(
    df, predictors, target_var, train_size=train_pct/100, random_state=rand_state
)

# Train model
lr_sm = train_statsmodels_ols(X_train, y_train)

# Main app layout with Tabs
tab_explore, tab_train, tab_diagnostics, tab_predict = st.tabs([
    "📊 Data Exploration", 
    "⚙️ Model & OLS Summary", 
    "📈 Diagnostic Plots", 
    "🔮 Sales Forecaster"
])

# ================= TAB 1: DATA EXPLORATION =================
with tab_explore:
    st.markdown("### 🔍 Dataset Overview")
    
    # Custom dashboard metric tiles
    col_stat1, col_stat2, col_stat3, col_stat4 = st.columns(4)
    with col_stat1:
        st.markdown(f"""
            <div class='dashboard-card'>
                <div class='card-label'>Total Records</div>
                <div class='card-val'>{df.shape[0]}</div>
            </div>
        """, unsafe_allow_html=True)
    with col_stat2:
        st.markdown(f"""
            <div class='dashboard-card'>
                <div class='card-label'>Avg Sales ($K)</div>
                <div class='card-val'>{df['Sales'].mean():.2f}</div>
            </div>
        """, unsafe_allow_html=True)
    with col_stat3:
        corr_val = df.corr()['Sales']['TV']
        st.markdown(f"""
            <div class='dashboard-card'>
                <div class='card-label'>TV-Sales Correlation</div>
                <div class='card-val'>{corr_val:.4f}</div>
            </div>
        """, unsafe_allow_html=True)
    with col_stat4:
        st.markdown(f"""
            <div class='dashboard-card'>
                <div class='card-label'>Missing Values</div>
                <div class='card-val'>{df.isnull().sum().sum()}</div>
            </div>
        """, unsafe_allow_html=True)
        
    col_left, col_right = st.columns([1, 1])
    
    with col_left:
        st.subheader("📋 Dataset Preview")
        st.dataframe(df, use_container_width=True, height=350)
        
        st.subheader("📈 Distribution Boxplots (Outlier Inspection)")
        fig_box, ax_box = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=df[["TV", "Radio", "Newspaper"]], ax=ax_box, palette="Set2")
        ax_box.set_title("Distribution of Ad Expenditures Across Platforms", fontsize=12)
        ax_box.set_ylabel("Expenditure ($ thousands)")
        st.pyplot(fig_box)
        
    with col_right:
        st.subheader("🔥 Correlation Heatmap")
        fig_heat, ax_heat = plt.subplots(figsize=(8, 6))
        sns.heatmap(df.corr(), cmap="YlGnBu", annot=True, fmt=".3f", linewidths=0.5, ax=ax_heat)
        ax_heat.set_title("Correlation Coefficient Matrix", fontsize=12)
        st.pyplot(fig_heat)
        
        st.subheader("🗺️ Interactive Relationship Scatter")
        x_axis = st.selectbox("Select X-axis variable:", ["TV", "Radio", "Newspaper"], index=0)
        fig_scatter = px.scatter(
            df, x=x_axis, y="Sales", 
            trendline="ols", 
            trendline_color_override="red",
            title=f"Relationship between {x_axis} Advertising and Sales",
            template="plotly_dark"
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

# ================= TAB 2: MODEL TRAINING & OLS SUMMARY =================
with tab_train:
    st.markdown("### 🏗️ Regression Model Summary")
    
    col_t_left, col_t_right = st.columns([2, 1])
    
    with col_t_left:
        st.subheader("📋 statsmodels OLS Regression Results")
        # Format the OLS summary to print as code block
        st.text(str(lr_sm.summary()))
        
    with col_t_right:
        st.subheader("📊 Fitted Coefficients")
        params_df = pd.DataFrame({
            "Coefficient Value": lr_sm.params,
            "P-value": lr_sm.pvalues,
            "Std Error": lr_sm.bse
        })
        st.dataframe(params_df.style.format("{:.5f}"), use_container_width=True)
        
        st.subheader("🏆 Performance Statistics")
        # Calculate test predictions
        X_test_sm = sm.add_constant(X_test, has_constant='add')
        y_train_pred = lr_sm.predict(sm.add_constant(X_train, has_constant='add'))
        y_test_pred = lr_sm.predict(X_test_sm)
        
        train_metrics = evaluate_predictions(y_train, y_train_pred)
        test_metrics = evaluate_predictions(y_test, y_test_pred)
        
        perf_data = {
            "Metric": ["R-squared", "Adjusted R-squared", "Root Mean Squared Error (RMSE)"],
            "Training Set": [lr_sm.rsquared, lr_sm.rsquared_adj, train_metrics["RMSE"]],
            "Testing Set": [test_metrics["R2"], "N/A", test_metrics["RMSE"]]
        }
        st.dataframe(pd.DataFrame(perf_data).set_index("Metric").style.format(
            formatter={
                "Training Set": lambda x: f"{x:.4f}" if isinstance(x, float) else str(x),
                "Testing Set": lambda x: f"{x:.4f}" if isinstance(x, float) else str(x)
            }
        ), use_container_width=True)
        
        # Insights alert
        r2_pct = test_metrics["R2"] * 100
        st.info(f"""
            💡 **Model Insight**: 
            - The R-squared value on the test set is **{test_metrics['R2']:.4f}**, indicating that approximately **{r2_pct:.1f}%** of the variance in sales is explained by the selected channels: {', '.join(predictors)}.
            - The model F-statistic p-value is **{lr_sm.f_pvalue:.2e}**, which indicates high statistical significance.
        """)

# ================= TAB 3: DIAGNOSTIC PLOTS =================
with tab_diagnostics:
    st.markdown("### 🔬 Model Verification & Diagnostics")
    
    col_d_left, col_d_right = st.columns(2)
    
    with col_d_left:
        st.subheader("📈 Regression Fit Chart")
        if len(predictors) == 1:
            # Simple Regression Visualization
            pred_col = predictors[0]
            
            fig_fit, ax_fit = plt.subplots(figsize=(10, 6))
            ax_fit.scatter(X_train[pred_col], y_train, color="royalblue", alpha=0.7, label="Train Data")
            ax_fit.scatter(X_test[pred_col], y_test, color="forestgreen", alpha=0.7, label="Test Data")
            
            # Draw line
            X_range = np.linspace(df[pred_col].min(), df[pred_col].max(), 100)
            X_range_df = pd.DataFrame({pred_col: X_range})
            y_range_pred = run_prediction(lr_sm, X_range_df, is_statsmodels=True)
            
            ax_fit.plot(X_range, y_range_pred, color="red", linewidth=2.5, label="Regression Line")
            ax_fit.set_xlabel(f"{pred_col} Advertising Budget ($ thousands)", fontsize=10)
            ax_fit.set_ylabel("Sales ($ thousands)", fontsize=10)
            ax_fit.set_title("Fitted Regression Line vs Actual Data Points", fontsize=12)
            ax_fit.legend()
            st.pyplot(fig_fit)
        else:
            # Multiple Regression Fit Plot: Actual vs Predicted
            fig_fit, ax_fit = plt.subplots(figsize=(10, 6))
            ax_fit.scatter(y_train, y_train_pred, color="royalblue", alpha=0.7, label="Train Set")
            ax_fit.scatter(y_test, y_test_pred, color="forestgreen", alpha=0.7, label="Test Set")
            
            # Diagonal identity line
            min_val = min(y_train.min(), y_test.min())
            max_val = max(y_train.max(), y_test.max())
            ax_fit.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label="Perfect Predictions")
            
            ax_fit.set_xlabel("Actual Sales ($ thousands)", fontsize=10)
            ax_fit.set_ylabel("Predicted Sales ($ thousands)", fontsize=10)
            ax_fit.set_title("Actual vs Predicted Sales Plot", fontsize=12)
            ax_fit.legend()
            st.pyplot(fig_fit)
            
        st.subheader("🎯 Distribution of Residuals")
        residuals = y_train - y_train_pred
        fig_res_dist, ax_res_dist = plt.subplots(figsize=(10, 5.5))
        sns.histplot(residuals, bins=15, kde=True, ax=ax_res_dist, color="purple", stat="density")
        ax_res_dist.set_title("Histogram and KDE of Residuals (Error Terms)", fontsize=12)
        ax_res_dist.set_xlabel("y_train - y_train_pred")
        st.pyplot(fig_res_dist)
        
    with col_d_right:
        st.subheader("🌀 Residuals vs Predictor (Pattern Inspection)")
        
        residuals_test = y_test - y_test_pred
        fig_res_scat, ax_res_scat = plt.subplots(figsize=(10, 6))
        
        # If simple regression, plot against single predictor. If multiple, plot against predicted sales.
        if len(predictors) == 1:
            ax_res_scat.scatter(X_test[predictors[0]], residuals_test, color="teal", alpha=0.8)
            ax_res_scat.set_xlabel(f"{predictors[0]} Advertising Budget", fontsize=10)
            ax_res_scat.set_title(f"Test Residuals vs {predictors[0]} Budget", fontsize=12)
        else:
            ax_res_scat.scatter(y_test_pred, residuals_test, color="teal", alpha=0.8)
            ax_res_scat.set_xlabel("Predicted Sales ($ thousands)", fontsize=10)
            ax_res_scat.set_title("Test Residuals vs Predicted Sales", fontsize=12)
            
        ax_res_scat.axhline(y=0, color="red", linestyle="--", linewidth=1.5)
        ax_res_scat.set_ylabel("Residuals (Actual - Predicted)", fontsize=10)
        st.pyplot(fig_res_scat)
        
        st.markdown("""
            #### 🔍 Assumption Verifications:
            1. **Normally Distributed Errors**: Check the histogram/KDE distribution. It should be approximately symmetric and bell-shaped, centered at zero.
            2. **Homoscedasticity / Residual Patterns**: In the residual scatter plot, the points should be randomly scattered around the zero line without forming any clear pattern (e.g., funnel shapes, curves).
            3. **Linearity**: A curve or non-random shape in the residuals indicate that a non-linear relationship may exist.
        """)

# ================= TAB 4: REAL-TIME SALES FORECASTER =================
with tab_predict:
    st.markdown("### 🔮 Real-Time Sales Forecaster")
    st.markdown("Use this tab to input custom marketing campaign budgets across advertising platforms and forecast the sales outcomes generated by the trained regression model.")
    
    col_p_left, col_p_right = st.columns([1, 1])
    
    with col_p_left:
        st.subheader("💡 Input Marketing Budgets ($ thousands)")
        
        # Sliders for user input - conditionally enabled based on selected features in the model,
        # but showing values for others for UI preview
        input_vals = {}
        for chan, col_style in [("TV", "#4D96FF"), ("Radio", "#2CA02C"), ("Newspaper", "#FF7F0E")]:
            is_active = chan in predictors
            label_suffix = " (Active Model Predictor)" if is_active else " (Disabled in Active Model Settings)"
            
            # Set default/max based on dataset
            df_max = float(df[chan].max())
            df_mean = float(df[chan].mean())
            
            val = st.slider(
                f"{chan} Advertising Budget{label_suffix}",
                min_value=0.0,
                max_value=round(df_max * 1.2, 1),
                value=round(df_mean, 1),
                step=1.0,
                key=f"input_{chan}"
            )
            input_vals[chan] = val
            
        st.info("💡 Adjust the budgets above. If a budget is 'Disabled in Active Model Settings', it is excluded from the current prediction model formula.")
        
    with col_p_right:
        st.subheader("📈 Predicted Sales Outcome")
        
        # Create input DataFrame with selected predictors
        pred_input_df = pd.DataFrame({col: [input_vals[col]] for col in predictors})
        
        # Run prediction
        try:
            pred_output = run_prediction(lr_sm, pred_input_df, is_statsmodels=True)
            predicted_sales = pred_output[0]
            
            # Display Prediction Card
            st.markdown(f"""
                <div class='forecast-card'>
                    <div class='forecast-label'>Forecasted Sales Volume</div>
                    <div class='forecast-val'>${predicted_sales:.3f}K</div>
                    <p style='color: #8A92A6; margin-top: 15px; font-size: 0.95rem;'>
                        Based on marketing mix: <br>
                        {" + ".join([f"<b>{k}</b>: ${v:.1f}K" for k, v in input_vals.items() if k in predictors])}
                    </p>
                </div>
            """, unsafe_allow_html=True)
            
            # Print equation
            coef_terms = []
            for i, pred in enumerate(predictors):
                coef_val = lr_sm.params[pred]
                coef_terms.append(f"({coef_val:.4f} × {pred})")
            equation = f"Sales = {lr_sm.params['const']:.4f} + " + " + ".join(coef_terms)
            
            st.markdown(f"""
                <div style='background-color: rgba(255, 255, 255, 0.03); border: 1px dashed rgba(255,255,255,0.1); border-radius: 10px; padding: 15px; margin-top: 15px;'>
                    <h5 style='margin-top:0; color:#8A92A6;'>Active Model Formula</h5>
                    <code style='font-size:0.95rem; color:#A5C9FF; word-wrap: break-word;'>{equation}</code>
                </div>
            """, unsafe_allow_html=True)
            
        except Exception as e:
            st.error(f"Error executing prediction: {e}")
            st.warning("Please ensure the selected model features match the input structure.")
