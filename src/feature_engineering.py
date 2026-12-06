
import os
import logging
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "processed", "cleaned_books.csv"
)

OUTPUT_FILE = os.path.join(
    BASE_DIR, "data", "processed", "featured_books.csv"
)


# ==========================================
# LOGGING CONFIGURATION
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================
# FEATURE ENGINEERING FUNCTION
# ==========================================

def engineer_features():

    try:

        # --------------------------------------
        # 1. LOAD CLEANED DATASET
        # --------------------------------------

        logger.info("Loading cleaned dataset...")

        if not os.path.exists(INPUT_FILE):
            raise FileNotFoundError(
                f"Input dataset not found: {INPUT_FILE}"
            )

        df = pd.read_csv(INPUT_FILE)

        print("\n========== ORIGINAL DATASET ==========")

        print("Dataset Shape:", df.shape)

        # --------------------------------------
        # 2. VALIDATE REQUIRED COLUMNS
        # --------------------------------------

        required_columns = [
            "title",
            "price",
            "rating",
            "availability",
            "category"
        ]

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing required columns: {missing_columns}"
            )

        # --------------------------------------
        # 3. TITLE FEATURES
        # --------------------------------------

        logger.info("Creating title features...")

        df["title"] = df["title"].fillna("").astype(str)

        df["title_length"] = df["title"].str.len()

        df["title_word_count"] = (
            df["title"].str.split().str.len()
        )

        # --------------------------------------
        # 4. RATING FEATURE
        # --------------------------------------

        logger.info("Converting ratings into numeric values...")

        rating_mapping = {
            "One": 1,
            "Two": 2,
            "Three": 3,
            "Four": 4,
            "Five": 5
        }

        df["rating_numeric"] = (
            df["rating"]
            .astype(str)
            .str.strip()
            .str.title()
            .map(rating_mapping)
        )

        # --------------------------------------
        # 5. AVAILABILITY FEATURE
        # --------------------------------------

        logger.info("Creating availability feature...")

        df["availability_numeric"] = (
            df["availability"]
            .astype(str)
            .str.contains("In stock", case=False)
            .astype(int)
        )

        # --------------------------------------
        # 6. CATEGORY FEATURE
        # --------------------------------------

        logger.info("Processing book categories...")

        df["category"] = (
            df["category"]
            .astype("string")
            .str.strip()
            .str.title()
        )

        if df["category"].isna().any() or (
            df["category"].str.len() == 0
        ).any():

            raise ValueError(
                "Missing or empty category values detected."
            )

        print("\n========== CATEGORY INFORMATION ==========")

        print("Unique Categories:", df["category"].nunique())

        print("\nTop 10 Categories:")

        print(df["category"].value_counts().head(10))

        # --------------------------------------
        # 7. PRICE CATEGORY
        # --------------------------------------

        logger.info("Creating price categories...")

        df["price"] = pd.to_numeric(
            df["price"],
            errors="coerce"
        )

        df["price_category"] = pd.cut(
            df["price"],
            bins=[0, 20, 40, 60, float("inf")],
            labels=[
                "Low",
                "Medium",
                "High",
                "Premium"
            ],
            include_lowest=True
        )

        # IMPORTANT:
        # price_category is derived from the target price.
        # Do not use it as a model input because that causes
        # target leakage.

        # --------------------------------------
        # 8. FEATURE VARIANCE CHECK
        # --------------------------------------

        print("\n========== FEATURE VARIANCE CHECK ==========")

        numeric_features = [
            "title_length",
            "title_word_count",
            "rating_numeric",
            "availability_numeric"
        ]

        print("\nUnique Values:")

        print(df[numeric_features].nunique())

        print("\nFeature Variance:")

        print(df[numeric_features].var())

        zero_variance_features = [
            col for col in numeric_features
            if df[col].nunique() <= 1
        ]

        print("\nZero-Variance Features:")

        print(zero_variance_features)

        # --------------------------------------
        # 9. FEATURED DATASET INFORMATION
        # --------------------------------------

        print("\n========== FEATURED DATASET ==========")

        print("Dataset Shape:", df.shape)

        print("\nColumn Names:")

        print(df.columns.tolist())

        print("\nMissing Values:")

        print(df.isnull().sum())

        print("\nDataset Preview:")

        print(df.head())

        # --------------------------------------
        # 10. SAVE FEATURED DATASET
        # --------------------------------------

        os.makedirs(
            os.path.dirname(OUTPUT_FILE),
            exist_ok=True
        )

        df.to_csv(
            OUTPUT_FILE,
            index=False
        )

        logger.info(
            "Featured dataset saved successfully: %s",
            OUTPUT_FILE
        )

        print("\nFeature engineering completed successfully.")

        return df

    except Exception as error:

        logger.exception(
            "Feature engineering failed: %s",
            error
        )

        raise


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    engineer_features()
