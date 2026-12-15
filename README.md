# Student Performance Prediction Using Machine Learning

## Project Overview

This project uses Machine Learning techniques to analyze and predict students' academic performance based on different factors, including:

- Hours Studied
- Previous Scores
- Extracurricular Activities
- Sleep Hours
- Sample Question Papers Practiced

The main objective is to understand how different factors relate to student performance and predict the Performance Index for a new student.

## Machine Learning Algorithms

Three regression algorithms are implemented and compared:

1. Linear Regression
2. K-Nearest Neighbors (KNN)
3. Decision Tree Regression

## Project Workflow

The project follows these steps:

1. Data Preprocessing
2. Exploratory Data Analysis (EDA) and Visualization
3. Data Splitting (Training and Testing)
4. Feature Scaling and Encoding
5. Model Training
6. Model Evaluation
7. Model Comparison
8. Prediction on New Student Data

## Evaluation Metrics

The models are evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

## Project Structure

```text
datasets/
│
├── preprocess/
│   ├── Student_Performance.csv
│   └── preprocessing.py
│
├── visualize/
│   └── visualize.py
│
├── modeling/
│   ├── modeling.py
│   └── Model_Results/
│
├── prediction/
│   └── prediction.py
│
├── .venv/
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_REPOSITORY_URL
```

### 2. Navigate to the Project Folder

```bash
cd datasets
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## How to Run

Run the scripts from their respective folders.

### Data Visualization

```bash
cd visualize
python visualize.py
```

### Model Training

```bash
cd ../modeling
python modeling.py
```

This trains and evaluates all three models and saves the trained models and evaluation results in the `Model_Results` folder.

### Student Performance Prediction

After training the models:

```bash
cd ../prediction
python prediction.py
```

Enter the student's details when prompted to get the predicted Performance Index.

## Results

The three regression models are compared using MAE, MSE, RMSE, and R² Score.

The best-performing model is selected based on its evaluation results.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib

## Project Purpose

This project is developed for learning and practicing the complete Machine Learning workflow, from data preprocessing to model training, evaluation, and prediction.
