# Sales Prediction using Python & Streamlit

An interactive Machine Learning web application and data pipeline built to predict Sales volume based on marketing campaign expenditures across TV, Radio, and Newspaper channels.

## 📊 Overview

This project implements a complete data science pipeline using the classic Advertising dataset (from ISLR). It builds a Simple and Multiple Linear Regression model using `statsmodels` (Ordinary Least Squares) and `scikit-learn` to forecast customer demand based on advertising budgets.

The project features a **high-fidelity interactive Streamlit dashboard** that allows users to:
1. **Explore & Analyze**: Inspect the dataset, check statistics, examine correlation matrices, and plot custom scatter/boxplots.
2. **Model Diagnostics**: Inspect OLS summary reports, fitted parameters, and check regression assumptions through residual distribution & pattern charts.
3. **Forecasting**: Simulate marketing budgets in real-time to forecast sales volume.

---

## 📈 Model Performance Metrics

Replicating simple linear regression of **Sales** vs **TV Budget** (using random state = 100, 70/30 train-test split):

- **Fitted Formula**: $\text{Sales} = 6.9487 + 0.0545 \times \text{TV}$
- **Training R-squared**: 0.816 (81.6% of the variance explained)
- **Testing R-squared**: 0.792 (79.2% of the variance explained on unseen data)
- **Testing RMSE**: 2.0193

---

## 🚀 Getting Started

### 📋 Prerequisites

Ensure you have Python 3.10+ installed. Install the required libraries:
```bash
pip install pandas numpy scikit-learn matplotlib seaborn statsmodels streamlit plotly
```

### 🏃 Running the Application

1. Clone this repository:
   ```bash
   git clone https://github.com/alance100/SALES-PREDICTION-USING-PYTHON.git
   cd SALES-PREDICTION-USING-PYTHON
   ```
2. Run the Streamlit server:
   ```bash
   streamlit run src/app.py
   ```
3. Alternatively, if you are on Windows, you can double-click `run.bat` or execute `.\run.ps1` in PowerShell.

---

## 📂 Project Structure

```text
├── data/
│   └── advertising.csv          # Advertising budget dataset
├── src/
│   ├── model.py                 # Core ML training and evaluation script
│   └── app.py                   # Streamlit web dashboard application
├── run.bat                      # Windows Command Prompt launcher
├── run.ps1                      # Windows PowerShell launcher
├── .gitignore                   # Ignored files (pycache, logs, models)
└── README.md                    # Project documentation
```
