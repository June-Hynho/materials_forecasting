README.md — Materials Demand Forecasting System
1. Project Overview

This project implements a machine-learning–based material demand forecasting system designed for large infrastructure organizations such as POWERGRID.
The solution predicts future material consumption using project-specific parameters such as:

Location

Tower type

Substation type

Budget

Tax rate

Project complexity

Time features (year, month, quarter)

The goal is to improve procurement planning, avoid shortages/overstocking, and optimize supply chain operations.

2. Features
Machine Learning

Random Forest and XGBoost regression models

Clean training pipeline

Feature engineering (date fields, project complexity)

Model performance evaluation

Saved models as .pkl

Multi-year forecasting support

Streamlit Application

Clean, simple data-entry style UI

Single project prediction

Batch prediction (CSV upload)

Monthly trend graph

Feature importance graph

Multi-year forecasting graph

PDF report generator

Automatic project complexity calculation

Model selection (Random Forest / XGBoost)

3. Project Structure
materials_forecasting/
│
├── app/
│   ├── app.py
│   ├── rf_model.pkl
│   ├── xgb_model.pkl
│
├── notebook/
│   └── materials_forecasting_notebook.ipynb
│
├── data/
│   └── materials_dataset.csv
│
└── README.md

4. Installation
Install Dependencies

Use the correct Python environment for your app (Python 3.10 in this project):

pip install streamlit
pip install scikit-learn
pip install xgboost
pip install reportlab
pip install matplotlib
pip install pandas
numpy


(If using Anaconda for the notebook, install packages inside that environment separately.)

5. Running the Application
1. Navigate to Streamlit app folder
cd materials_forecasting/app

2. Run Streamlit
streamlit run app.py


Streamlit UI will open in your browser at:

http://localhost:8501

6. Training the Models (Notebook)

The Jupyter notebook includes:

Data loading

Preprocessing

Label encoding

Feature generation

Model training (RandomForest, XGBoost)

Saving .pkl models:

pickle.dump(rf_model, open("rf_model.pkl", "wb"))
pickle.dump(xgb_model, open("xgb_model.pkl", "wb"))


Copy these .pkl files into the app/ directory.

7. Input Format for Batch Prediction

Upload a CSV with the following columns:

location
tower_type
substation_type
budget
tax_rate
project_complexity
year
month
quarter


String values will be auto-mapped into numerical encodings.

8. Output

For single or batch predictions, the system provides:

Predicted material consumption

Trend graphs

Multi-year forecasting

Optional PDF report summarizing results

9. Technical Details
Models Used

RandomForestRegressor

XGBRegressor

Feature Engineering

Time-based features (year, month, quarter)

Numerical encoding for categorical features

Domain-based project complexity metric

Evaluation Metrics

R² Score

MSE

The Random Forest model achieved strong performance (~0.96 R²).

10. Use Cases

Material procurement planning

Forecasting project material requirements

Inventory optimization

Demand-supply balancing

Cost overrun prevention

11. Future Enhancements

Real-time API integration

Historical actual consumption upload

Multiple model ensembles

Hyperparameter-tuned models

Integration with Power BI

Time-series specific models (Prophet, ARIMA)

12. Contributors

Student: Your Name

Under guidance of: Professor / Organization

13. License

This project is for academic and educational use.