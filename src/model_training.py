
import os
import logging
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

INPUT_FILE = os.path.join(
    BASE_DIR, "data", "processed", "featured_books.csv"
)

MODEL_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODEL_DIR, exist_ok=True)


# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)


# ==========================================
# MODEL TRAINING
# ==========================================

def train_models():

    try:

        # --------------------------------------
        # 1. LOAD DATASET
        # --------------------------------------

        logger.info("Loading featured dataset...")

        if not os.path.exists(INPUT_FILE):
            raise FileNotFoundError(
                f"Dataset not found: {INPUT_FILE}"
            )

        df = pd.read_csv(INPUT_FILE)

        print("\n========== DATASET INFORMATION ==========")

        print("Dataset Shape:", df.shape)

        # --------------------------------------
        # 2. SELECT FEATURES AND TARGET
        # --------------------------------------

        numerical_features = [
            "title_length",
            "title_word_count",
            "rating_numeric",
            "availability_numeric"
        ]

        categorical_features = [
            "category"
        ]

        target_column = "price"

        required_columns = (
            numerical_features
            + categorical_features
            + [target_column]
        )

        missing_columns = [
            col for col in required_columns
            if col not in df.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        # --------------------------------------
        # 3. CLEAN MODEL INPUT
        # --------------------------------------

        df[target_column] = pd.to_numeric(
            df[target_column],
            errors="coerce"
        )

        df = df.dropna(
            subset=[target_column]
        ).copy()

        df = df[
            df[target_column] > 0
        ].copy()

        # --------------------------------------
        # 4. REMOVE ZERO-VARIANCE NUMERICAL FEATURES
        # --------------------------------------

        print("\n========== FEATURE VARIANCE CHECK ==========")

        print(df[numerical_features].nunique())

        zero_variance_features = [
            col for col in numerical_features
            if df[col].nunique() <= 1
        ]

        print("\nZero-Variance Features:")
        print(zero_variance_features)

        numerical_features = [
            col for col in numerical_features
            if col not in zero_variance_features
        ]

        if not numerical_features:
            raise ValueError(
                "No useful numerical features available."
            )

        # --------------------------------------
        # 5. SELECT X AND Y
        # --------------------------------------

        X = df[
            numerical_features + categorical_features
        ].copy()

        y = df[target_column].copy()

        print("\nNumerical Features:")
        print(numerical_features)

        print("\nCategorical Features:")
        print(categorical_features)

        print("\nUnique Categories:")
        print(X["category"].nunique())

        print("\nTarget:", target_column)

        # --------------------------------------
        # 6. TRAIN TEST SPLIT
        # --------------------------------------

        X_train, X_test, y_train, y_test = train_test_split(
            X,
            y,
            test_size=0.2,
            random_state=42
        )

        print("\n========== TRAIN TEST SPLIT ==========")

        print("Training Records:", len(X_train))
        print("Testing Records:", len(X_test))

        # --------------------------------------
        # 7. NUMERICAL PREPROCESSING
        # --------------------------------------

        numerical_transformer = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="median")
                ),
                (
                    "scaler",
                    StandardScaler()
                )
            ]
        )

        # --------------------------------------
        # 8. CATEGORICAL PREPROCESSING
        # --------------------------------------

        categorical_transformer = Pipeline(
            steps=[
                (
                    "imputer",
                    SimpleImputer(strategy="most_frequent")
                ),
                (
                    "encoder",
                    OneHotEncoder(handle_unknown="ignore")
                )
            ]
        )

        # --------------------------------------
        # 9. COLUMN TRANSFORMER
        # --------------------------------------

        preprocessor = ColumnTransformer(
            transformers=[
                (
                    "numerical",
                    numerical_transformer,
                    numerical_features
                ),
                (
                    "categorical",
                    categorical_transformer,
                    categorical_features
                )
            ]
        )

        # --------------------------------------
        # 10. DEFINE MODELS
        # --------------------------------------

        models = {

            "Linear Regression": LinearRegression(),

            "Decision Tree": DecisionTreeRegressor(
                max_depth=5,
                min_samples_split=10,
                random_state=42
            ),

            "Random Forest": RandomForestRegressor(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                n_jobs=-1
            )
        }

        results = []

        # --------------------------------------
        # 11. TRAIN MODELS
        # --------------------------------------

        for name, model in models.items():

            print(f"\nTraining {name}...")

            pipeline = Pipeline(
                steps=[
                    ("preprocessor", preprocessor),
                    ("model", model)
                ]
            )

            pipeline.fit(
                X_train,
                y_train
            )

            predictions = pipeline.predict(
                X_test
            )

            # ----------------------------------
            # SAVE MODEL
            # ----------------------------------

            model_filename = (
                name.lower().replace(" ", "_") + ".pkl"
            )

            model_path = os.path.join(
                MODEL_DIR,
                model_filename
            )

            joblib.dump(
                pipeline,
                model_path
            )

            results.append({

                "Model": name,

                "Model_Path": model_path,

                "Actual": y_test.tolist(),

                "Predicted": predictions.tolist()

            })

            logger.info(
                "%s training completed.",
                name
            )

        # --------------------------------------
        # 12. SAVE TEST DATA
        # --------------------------------------

        test_results = pd.DataFrame({

            "Actual": y_test.values

        })

        test_results.to_csv(
            os.path.join(
                MODEL_DIR,
                "test_actual.csv"
            ),
            index=False
        )

        # --------------------------------------
        # 13. SAVE MODEL PREDICTIONS
        # --------------------------------------

        for result in results:

            filename = (
                result["Model"].lower().replace(" ", "_")
                + "_predictions.csv"
            )

            prediction_df = pd.DataFrame({

                "Actual": result["Actual"],

                "Predicted": result["Predicted"]

            })

            prediction_df.to_csv(
                os.path.join(
                    MODEL_DIR,
                    filename
                ),
                index=False
            )

        # --------------------------------------
        # 14. COMPLETION
        # --------------------------------------

        logger.info(
            "All models trained and saved successfully."
        )

        print("\n========== MODEL TRAINING COMPLETED ==========")

        print("\nModels saved in:", MODEL_DIR)

        print("\nTrained Models:")

        for result in results:
            print("-", result["Model"])

        return results

    except Exception as error:

        logger.exception(
            "Model training failed: %s",
            error
        )

        raise


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    results = train_models()
