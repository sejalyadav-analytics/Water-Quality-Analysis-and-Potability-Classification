# 💧 Water Quality Analysis and Potability Classification

An interactive data-analysis and machine-learning project that explores water-quality measurements and demonstrates a classification model for the potability label in the dataset. The project includes data exploration, model evaluation reports, and a Streamlit dashboard.

## Project Overview

This project investigates water-quality parameters, explores data quality and distributions, compares classification models, and provides an interactive dashboard to demonstrate predictions using sample measurements.

> **Important:** This is an educational machine-learning demonstration. A prediction does not certify drinking-water safety. Appropriate laboratory testing and applicable standards are required.

## Objectives

- Explore the water-quality dataset and its features.
- Identify missing values and examine descriptive statistics.
- Compare classification algorithms using evaluation metrics.
- Visualize data distributions, correlations, and model results.
- Provide an interactive Streamlit application for exploration and demonstration.

## Technologies

- **Python**
- **Pandas, NumPy** – data manipulation and analysis
- **Matplotlib, Seaborn, Plotly** – visualization
- **Scikit-learn** – preprocessing, model training and evaluation
- **XGBoost** – model experimentation (where implemented)
- **Streamlit** – interactive dashboard

## Machine-Learning Models

The project workflow compares the following models, where implemented in the analysis:

- Logistic Regression
- Decision Tree
- Random Forest
- Extra Trees
- XGBoost

The interactive dashboard's sample-prediction feature uses a **Decision Tree classifier** with median imputation and class weighting. The dashboard's demonstration metrics are calculated separately and may not be identical to the comparison results produced by the original analysis workflow.

## Dashboard — AquaInsight

The Streamlit application provides these pages:

- **Overview:** dataset summary, sample counts, potability-class distribution, missing-value overview and demonstration-model metrics.
- **Explore Data:** inspect columns and records, visualize numerical distributions, view correlation heatmaps and download the dataset.
- **Model Performance:** view the original model-comparison report and feature-importance report, when available.
- **Water Quality Demonstration:** enter water-quality measurements and view the model's predicted class and model probability.
- **Conclusion:** project summary, techniques, benefits, limitations and future scope.

## Visualizations

Analysis figures and screenshots generated for this project are available in the repository:

📁 [Browse outputs/figures](outputs/figures/)

## Project Structure

```
Water-Quality-Analysis-and-Potability-Classification/
├── app.py
├── main.py
├── requirements.txt
├── data/
├── outputs/
│   ├── figures/
│   └── reports/
└── README.md
```

*The folders and report files listed above may vary according to the files included in the repository.*

## Run Locally

### 1. Clone the repository

```bash
git clone https://github.com/sejalyadav-analytics/Water-Quality-Analysis-and-Potability-Classification.git
cd Water-Quality-Analysis-and-Potability-Classification
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Run the analysis workflow

```bash
python main.py
```

### 4. Launch the Streamlit dashboard

```bash
python -m streamlit run app.py
```

## Deploy on Streamlit Community Cloud

1. Sign in at [Streamlit Community Cloud](https://share.streamlit.io/) using GitHub.
2. Choose **Create app**.
3. Select this repository and the `main` branch.
4. Set the main file path to `app.py`.
5. Click **Deploy**.

Once deployment is complete, add the public dashboard URL here:

**Live Dashboard:** *Add your Streamlit app URL after deployment.*

## Limitations

- Predictions are dependent on the dataset and model assumptions.
- The interactive prediction model is a demonstration and can make incorrect predictions.
- Dataset values and units should not be treated as universal water-quality thresholds.
- A model output cannot replace certified laboratory testing or regulatory assessment.
- Performance on the dataset may not generalize to new locations or water sources.

## Future Scope

- Conduct further model tuning and evaluation.
- Test models on independent water-quality datasets.
- Add explainability tools such as SHAP.
- Expand visualizations and dashboard functionality.
- Explore sensor-based or real-time data integration, where appropriate.

---

**Project:** Water Quality Analysis and Potability Classification  
**Dashboard:** Streamlit (AquaInsight)
