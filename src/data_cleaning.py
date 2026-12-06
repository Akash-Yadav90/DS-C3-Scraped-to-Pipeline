
import os
import logging
import pandas as pd

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

RAW_FILE = os.path.join(
    BASE_DIR, "data", "raw", "scraped_books.csv"
)

PROCESSED_DIR = os.path.join(
    BASE_DIR, "data", "processed"
)

OUTPUT_FILE = os.path.join(
    PROCESSED_DIR, "cleaned_books.csv"
)


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================
# DATA CLEANING FUNCTION
# ==========================================

def clean_data():

    os.makedirs(PROCESSED_DIR, exist_ok=True)

    # --------------------------------------
    # 1. LOAD RAW DATASET
    # --------------------------------------

    if not os.path.exists(RAW_FILE):
        raise FileNotFoundError(
            f"Raw dataset not found: {RAW_FILE}"
        )

    df = pd.read_csv(RAW_FILE)

    print("\n========== ORIGINAL DATASET ==========")

    print("Total Records:", len(df))
    print("Total Columns:", len(df.columns))

    # --------------------------------------
    # 2. VALIDATE REQUIRED COLUMNS
    # --------------------------------------

    required_columns = [
        "title",
        "price",
        "rating",
        "availability",
        "category",
        "product_url",
        "image_url"
    ]

    missing_columns = [
        col for col in required_columns
        if col not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    df = df[required_columns].copy()

    # --------------------------------------
    # 3. INITIAL DATA QUALITY CHECK
    # --------------------------------------

    print("\n========== MISSING VALUES ==========")

    print(df.isnull().sum())

    print("\n========== DUPLICATE RECORDS ==========")

    print("Duplicates:", df.duplicated().sum())

    original_count = len(df)

    # --------------------------------------
    # 4. REMOVE DUPLICATES
    # --------------------------------------

    df.drop_duplicates(
        subset=["product_url"],
        inplace=True
    )

    # --------------------------------------
    # 5. CLEAN TEXT COLUMNS
    # --------------------------------------

    text_columns = [
        "title",
        "rating",
        "availability",
        "category",
        "product_url",
        "image_url"
    ]

    for column in text_columns:

        df[column] = (
            df[column]
            .astype("string")
            .str.strip()
        )

    # --------------------------------------
    # 6. CONVERT PRICE TO NUMERIC
    # --------------------------------------

    df["price"] = (
        df["price"]
        .astype("string")
        .str.extract(r"(\d+(?:\.\d+)?)")[0]
    )

    df["price"] = pd.to_numeric(
        df["price"],
        errors="coerce"
    )

    print("\n========== PRICE CONVERSION ==========")

    print(df["price"].head())

    print("Invalid Prices:", df["price"].isna().sum())

    # --------------------------------------
    # 7. HANDLE MISSING VALUES
    # --------------------------------------

    required_data = [
        "title",
        "price",
        "rating",
        "category",
        "product_url"
    ]

    df.dropna(
        subset=required_data,
        inplace=True
    )

    # Remove empty text values
    for column in [
        "title",
        "rating",
        "category",
        "product_url"
    ]:

        df = df[
            df[column].str.len() > 0
        ].copy()

    # --------------------------------------
    # 8. VALIDATE RATINGS
    # --------------------------------------

    valid_ratings = [
        "One",
        "Two",
        "Three",
        "Four",
        "Five"
    ]

    df = df[
        df["rating"].isin(valid_ratings)
    ].copy()

    # --------------------------------------
    # 9. STANDARDIZE AVAILABILITY
    # --------------------------------------

    df["availability"] = (
        df["availability"]
        .str.replace(r"\s+", " ", regex=True)
        .str.strip()
    )

    # --------------------------------------
    # 10. REMOVE INVALID PRICES
    # --------------------------------------

    df = df[
        df["price"] > 0
    ].copy()

    # --------------------------------------
    # 11. RESET INDEX
    # --------------------------------------

    df.reset_index(
        drop=True,
        inplace=True
    )

    # --------------------------------------
    # 12. FINAL DATA QUALITY REPORT
    # --------------------------------------

    print("\n========== CLEANING SUMMARY ==========")

    print("Original Records:", original_count)

    print("Final Records:", len(df))

    print("Removed Records:", original_count - len(df))

    print("\n========== FINAL DATA TYPES ==========")

    print(df.dtypes)

    print("\n========== FINAL MISSING VALUES ==========")

    print(df.isnull().sum())

    print("\n========== CATEGORY SUMMARY ==========")

    print("Unique Categories:", df["category"].nunique())

    print(df["category"].value_counts())

    print("\n========== PRICE STATISTICS ==========")

    print(df["price"].describe())

    print("\n========== RATING DISTRIBUTION ==========")

    print(df["rating"].value_counts())

    # --------------------------------------
    # 13. SAVE CLEANED DATASET
    # --------------------------------------

    df.to_csv(
        OUTPUT_FILE,
        index=False,
        encoding="utf-8"
    )

    logger.info(
        "Data cleaning completed successfully."
    )

    logger.info(
        "Cleaned dataset saved at: %s",
        OUTPUT_FILE
    )

    return df


# ==========================================
# EXECUTION
# ==========================================

if __name__ == "__main__":

    cleaned_df = clean_data()

    print("\n========== FINAL RESULT ==========")

    print(cleaned_df.head())

    print("\nCleaned Dataset Shape:", cleaned_df.shape)