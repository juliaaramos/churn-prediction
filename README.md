# Customer Churn Prediction for a Telecommunications Company

## 1. Description

This project aims to predict customer churn for a telecommunications company. By leveraging machine learning, the model identifies customers who are at a high risk of canceling their service. The project encompasses the entire data science lifecycle, including Exploratory Data Analysis (EDA), feature engineering, model training, hyperparameter tuning, and interpretation. The final model provides actionable insights that can be used to develop targeted retention strategies, ultimately reducing revenue loss and improving customer loyalty.

## 2. Technologies and Tools

- **Programming Language:** Python 3
- **Core Libraries:**
  - **Data Manipulation:** Pandas, NumPy
  - **Data Visualization:** Matplotlib, Seaborn
  - **Machine Learning:** Scikit-learn, LightGBM
  - **Hyperparameter Tuning:** Optuna
  - **Model Interpretation:** SHAP
- **Environment:** Jupyter Notebooks

## 3. Business Problem and Project Objective

**Business Problem:** In the competitive telecommunications industry, customer acquisition is significantly more expensive than customer retention. Losing customers (churn) leads to a direct loss of revenue and market share. The company needs a proactive way to identify at-risk customers before they decide to leave.

**Project Objective:** The primary goal is to build a robust classification model that accurately predicts the likelihood of a customer churning. The project aims to:
1.  Identify the key drivers and patterns associated with customer churn.
2.  Develop a high-performing model to rank customers by their churn probability.
3.  Translate the model's performance into a tangible financial impact to demonstrate its business value.

## 4. Main Insights from Exploratory Data Analysis (EDA)

- **High Usage Correlates with Churn:** Customers with significantly higher `day_minutes` and `evening_minutes` were more likely to churn.
- **Customer Service Calls are Critical:** A high number of `customer_service_calls` (4 or more) is a very strong indicator of churn.
- **Voicemail Engagement Signals Loyalty:** Customers who use the voicemail service (`vmail_message` > 0) are less likely to churn.
- **International Plan Impact:** Customers with an international plan have a much higher churn rate.
- **`state` Variable:** The `state` feature showed negligible predictive power and was removed to reduce model complexity.
- **Data Anomaly:** The `night_calls` feature was on a different scale compared to other call features. It was adjusted by a scaling factor to create `night_calls_adjusted` for more consistent analysis.

## 5. Modeling Pipeline

The modeling process was structured to ensure robustness and interpretability:

1.  **Feature Engineering:** New features were created to capture complex behaviors:
    *   `total_minutes`: Sum of all call minutes to represent overall usage.
    *   Proportional usage features (e.g., `day_minutes_pct`): To normalize usage patterns.
    *   Behavioral flags (`high_support_calls`, `uses_voicemail`): To convert skewed distributions into clear signals.

2.  **Model Comparison:** Several linear (Logistic Regression, Linear SVC, KNN) and tree-based (Decision Tree, Random Forest, LightGBM) models were evaluated using Stratified K-Fold Cross-Validation. **LightGBM** was selected as the best-performing model due to its superior ROC-AUC score.

3.  **Feature Selection:** `RecursiveFeatureEliminator` (RFECV) was used with the LightGBM model to select the most relevant features. This process reduced the feature set from 18 to 16, removing `high_support_calls` and `has_vmail_plan` due to redundancy with other features.

4.  **Hyperparameter Tuning:** **Optuna** was used to perform Bayesian optimization and find the optimal hyperparameters for the LightGBM model, maximizing the cross-validated ROC-AUC score.

5.  **Model Interpretation:** **SHAP (SHapley Additive exPlanations)** was used to explain the final model's predictions. Key findings include:
    *   `night_calls_adjusted`, `customer_service_calls`, and usage minutes (`evening_minutes`, `total_minutes`) were the most impactful features.
    *   High `customer_service_calls` and high usage minutes consistently increased churn risk.
    *   High `night_minutes_pct` was a strong indicator of customer retention.

## 6. Model Performance

The final tuned LightGBM model was evaluated on the unseen test set, achieving excellent performance.

| Metric                | Score    |
| --------------------- | -------- |
| **ROC-AUC**           | **0.983**|
| **Gini**              | **0.966**|
| **Accuracy**          | **93.9%**|
| **Precision (Churn)** | **92.8%**|
| **Recall (Churn)**    | **94.9%**|
| **F1-Score (Churn)**  | **93.8%**|

### Confusion Matrix (Test Set)

|                   | Predicted: Non-Churner | Predicted: Churner |
| ----------------- | ---------------------- | ------------------ |
| **Actual: Non-Churner** | 475 (TN)               | 35 (FP)            |
| **Actual: Churner**     | 25 (FN)                | 465 (TP)           |

## 7. Financial Results

A financial impact analysis was conducted based on the model's performance on the test set and the following assumptions:
- **Average Revenue Per User (ARPU):** $50/month
- **Retention Offer:** 10% discount for 6 months for customers predicted to churn.
- **Lost LTV Horizon:** 12 months.

| Financial Metric                      | Value         |
| ------------------------------------- | ------------- |
| Total Retained Revenue (from TPs)     | $125,550.00   |
| Total Cost of Unnecessary Offers (from FPs) | -$1,050.00      |
| Total Revenue Lost (from FNs)         | -$15,000.00   |
| **Net Financial Impact**              | **$109,470.00** |

This analysis demonstrates a significant potential return on investment, confirming the project's business value.

## 8. How to Run the Project

This section provides a step-by-step guide to set up the environment and run the project on your local machine.

### Prerequisites

Before you begin, ensure you have the following installed on your system:
-   [Python](https://www.python.org/downloads/) (version 3.8 or higher is recommended)
-   [Git](https://git-scm.com/downloads/) for version control

### Step 1: Clone the Repository

First, open your terminal or command prompt and clone the project repository from GitHub to your local machine.

```bash
git clone https://github.com/juliaaramos/churn-prediction.git
cd hurn-prediction
```

### Step 2: Create and Activate a Virtual Environment

It is a best practice to create a virtual environment to manage project-specific dependencies. This prevents conflicts with other Python projects on your system.

1.  **Create the virtual environment** in the project's root directory:
    ```bash
    python -m venv venv
    ```

2.  **Activate the virtual environment:**
    -   On **Windows**:
        ```bash
        venv\Scripts\activate
        ```
    -   On **macOS/Linux**:
        ```bash
        source venv/bin/activate
        ```
    Once activated, you will see `(venv)` at the beginning of your terminal prompt.

### Step 3: Install Project Dependencies

This project is structured as an installable package thanks to the [`setup.py`](setup.py) file. The [`requirements.txt`](requirements.txt) file lists all necessary libraries and includes the `-e .` command, which installs the local `src` directory in "editable" mode.

Install all dependencies with a single command:

```bash
pip install -r requirements.txt
```
This command will automatically:
1.  Install all required third-party libraries, such as Pandas, Scikit-learn, and LightGBM.
2.  Install your project's `src` folder as a local package. This makes all custom modules (e.g., [`src/model_utils.py`](src/model_utils.py), [`src/eda_utils.py`](src/eda_utils.py)) importable from anywhere within the project, including the Jupyter notebooks.

### Step 4: Execute the Jupyter Notebooks

The project workflow is divided into two main notebooks that must be run in the specified order, as the second notebook depends on the output of the first.

1.  **Launch the Jupyter Notebook server** from your terminal (ensure you are in the project's root directory):
    ```bash
    jupyter notebook
    ```
    This will open a new tab in your web browser showing the project's file structure.

2.  **Run the EDA Notebook:**
    -   In the browser, navigate to the `notebooks/` directory and open **[`EDA.ipynb`](notebooks/EDA.ipynb)**.
    -   Run all cells in the notebook from top to bottom.
    -   **Purpose:** This notebook performs the initial data loading, cleaning, exploratory data analysis, and basic feature engineering. Its final step is to save the cleaned dataset as `data/processed/churn_cleaned.csv`.

3.  **Run the Modeling Notebook:**
    -   After the EDA notebook has finished, open **[`Modelling.ipynb`](notebooks/Modelling.ipynb)**.
    -   Run all cells in this notebook from top to bottom.
    -   **Purpose:** This notebook loads the `churn_cleaned.csv` file and executes the complete machine learning pipeline, including advanced feature engineering, model training, hyperparameter tuning with Optuna, final evaluation, and model interpretation with SHAP.
// ...existing code...