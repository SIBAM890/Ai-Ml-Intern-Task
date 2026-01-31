# 🍷 Wine Quality Prediction | AI & ML Internship

![Python](https://img.shields.io/badge/Python-3.8%2B-blue?style=for-the-badge&logo=python&logoColor=white)
![Scikit-Learn](https://img.shields.io/badge/scikit--learn-%23F7931E.svg?style=for-the-badge&logo=scikit-learn&logoColor=white)
![Pandas](https://img.shields.io/badge/pandas-%23150458.svg?style=for-the-badge&logo=pandas&logoColor=white)
![Status](https://img.shields.io/badge/Status-Completed-success?style=for-the-badge)

## 📌 Project Overview

This repository contains the practical tasks and final project completed during my AI & ML Internship. The core focus was on analyzing a wine quality dataset, performing Exploratory Data Analysis (EDA), and building Machine Learning models to predict wine quality.

The final project has been modularized into a robust pipeline located in the `wine-quality-prediction/` directory.

---

## 📂 Repository Structure

```
Ai-Ml-Intern-Task/
│
├── wine-quality-prediction/    # 🚀 Final Modularized Project
│   ├── data/                   # Dataset
│   ├── notebooks/              # Jupyter Notebooks
│   ├── src/                    # Source Code (EDA, Training, Utils)
│   ├── results/                # Outputs
│   ├── main.py                 # Pipeline Entry Point
│   └── requirements.txt        # Dependencies
│
├── Task-1/ to Task-11/         # 📝 Individual Learning Tasks
│   ├── Task-1: Loading Data
│   ├── Task-2: Data Exploration
│   ├── Task-3: Null Checks
│   ├── Task-4: Visualization
│   ├── ...
│   └── Task-11: Hyperparameter Tuning
│
├── winequality.csv             # Raw Dataset
└── README.md                   # Project Documentation
```

---

## 📊 Key Insights & Analysis

Data analysis revealed that the dataset is slightly imbalanced, with most wines rated between 5 and 6.

### 🔬 Model Performance
We trained multiple models to classify wine as "Good" (Quality >= 7) or "Not Good".

| Model | Accuracy |
|-------|----------|
| **Random Forest** | **0.9000** 🏆 |
| **KNN** | 0.8812 |
| **SVM** | 0.8750 |
| **Decision Tree** | 0.8656 |
| **Logistic Regression** | 0.8656 |

*Note: Random Forest and SVM performed best due to their ability to capture non-linear relationships in the chemical features.*

---

## 🚀 Getting Started

To run the project locally:

### 1. Clone the Repository
```bash
git clone https://github.com/SIBAM890/Ai-Ml-Intern-Task.git
cd Ai-Ml-Intern-Task
```

### 2. Install Dependencies
```bash
pip install -r wine-quality-prediction/requirements.txt
```

### 3. Run the Pipeline
You can run the full analysis pipeline using the main script:
```bash
python wine-quality-prediction/main.py
```

Or explore the interactive notebook in `wine-quality-prediction/notebooks/`.

---

## 👨‍💻 Author
**Sibam Prasad Sahoo**  
AI & ML Intern
