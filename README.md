# End-to-End Machine Learning Pipeline: Book Price Prediction

An automated machine learning pipeline that scrapes book data, cleans and transforms it, engineers features, trains multiple regression models, and evaluates their performance.

## Project Overview

This project demonstrates an end-to-end data science workflow using the Books to Scrape website.

The pipeline automatically performs:

1. Web scraping
2. Data cleaning and preprocessing
3. Feature engineering
4. Model training
5. Model evaluation
6. Report and visualization generation

## Dataset

**Source:** Books to Scrape

Dataset contains 1,000 book records with information such as:

- Book title
- Price
- Rating
- Availability
- Category
- Product URL
- Image URL

## Technologies Used

- Python
- Requests
- BeautifulSoup
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib

## Machine Learning Models

The project trains and compares three regression algorithms:

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

### Evaluation Metrics

Models are evaluated using:

- Mean Absolute Error (MAE)
- Mean Squared Error (MSE)
- Root Mean Squared Error (RMSE)
- R² Score

The evaluation results are saved in `reports/evaluation_report.csv`.

## Project Structure

```text
DS-C3-Scraped-to-Pipeline/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
├── reports/
│   └── figures/
├── logs/
│
├── src/
│   ├── scraper.py
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── model_training.py
│   ├── model_evaluation.py
│   └── pipeline.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/Akash-Yadav90/DS-C3-Scraped-to-Pipeline.git
```

### 2. Navigate to the Project

```bash
cd DS-C3-Scraped-to-Pipeline
```

### 3. Create a Virtual Environment

```bash
python -m venv .venv
```

### 4. Activate the Environment

Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

## Run the Complete Pipeline

Execute the following command from the project root:

```bash
python -m src.pipeline
```

The pipeline automatically executes all stages and generates trained models, evaluation reports, visualizations, and logs.

## Generated Outputs

| Output | Location |
|---|---|
| Raw scraped dataset | `data/raw/` |
| Cleaned dataset | `data/processed/` |
| Featured dataset | `data/processed/` |
| Trained models | `models/` |
| Model predictions | `models/` |
| Evaluation report | `reports/` |
| Performance graphs | `reports/figures/` |
| Pipeline logs | `logs/` |

## Key Features

- Automated web scraping with pagination
- Data validation and cleaning
- Numerical and categorical feature engineering
- Categorical encoding using One-Hot Encoding
- Multiple regression model training
- Model performance comparison
- Automated report and graph generation
- End-to-end execution through a single command

## Learning Outcomes

Through this project, I gained practical experience in:

- Web scraping and data extraction
- Data preprocessing and feature engineering
- Building Scikit-learn pipelines
- Training and evaluating regression models
- Organizing modular Python projects
- Automating machine learning workflows

## Author

**Akash Kumar**

B.Tech – Computer Science and Engineering  
Specialization: Artificial Intelligence and Data Science

GitHub: [Akash-Yadav90](https://github.com/Akash-Yadav90)

LinkedIn: [Akash Kumar](https://linkedin.com/in/akash-kumar-131452381/)
```

### Your task

1. Replace the content in `README.md`.
2. Save the file.
3. Don't upload anything yet.

Reply **done** when finished. Next, we'll verify GitHub files and upload the project. 🚀