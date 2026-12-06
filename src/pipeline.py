import logging
import os
import sys
import time

# Add project root to Python path
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(BASE_DIR)

from src.scraper import scrape_books
from src.data_cleaning import clean_data
from src.feature_engineering import engineer_features
from src.model_training import train_models
from src.model_evaluation import evaluate_models


# Configure logging
LOG_DIR = os.path.join(BASE_DIR, "logs")
os.makedirs(LOG_DIR, exist_ok=True)

logging.basicConfig(
    filename=os.path.join(LOG_DIR, "pipeline.log"),
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)


def run_pipeline():

    start_time = time.time()

    print("\n========== END-TO-END ML PIPELINE ==========")

    try:
        print("\nSTEP 1: Web Scraping")
        logging.info("Starting web scraping")
        scrape_books()

        print("\nSTEP 2: Data Cleaning")
        logging.info("Starting data cleaning")
        clean_data()

        print("\nSTEP 3: Feature Engineering")
        logging.info("Starting feature engineering")
        engineer_features()

        print("\nSTEP 4: Model Training")
        logging.info("Starting model training")
        train_models()

        print("\nSTEP 5: Model Evaluation")
        logging.info("Starting model evaluation")
        evaluate_models()

        elapsed_time = time.time() - start_time

        print("\n========== PIPELINE COMPLETED ==========")
        print(f"Total Execution Time: {elapsed_time:.2f} seconds")

        logging.info("Pipeline completed successfully")

    except Exception as error:
        logging.exception("Pipeline failed")
        print("\nPIPELINE FAILED!")
        print("Error:", error)


if __name__ == "__main__":
    run_pipeline()