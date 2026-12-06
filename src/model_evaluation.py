
import os
import logging
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

# ==========================================
# CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

MODEL_DIR = os.path.join(BASE_DIR, "models")

REPORT_DIR = os.path.join(BASE_DIR, "reports")

FIGURE_DIR = os.path.join(REPORT_DIR, "figures")

os.makedirs(FIGURE_DIR, exist_ok=True)
os.makedirs(REPORT_DIR, exist_ok=True)

# ==========================================
# LOGGING
# ==========================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

logger = logging.getLogger(__name__)

# ==========================================
# MODEL EVALUATION
# ==========================================

def evaluate_models():

    try:

        model_files = {
            "Linear Regression": "linear_regression_predictions.csv",
            "Decision Tree": "decision_tree_predictions.csv",
            "Random Forest": "random_forest_predictions.csv"
        }

        evaluation_results = []

        # --------------------------------------
        # 1. LOAD PREDICTION FILES
        # --------------------------------------

        for model_name, filename in model_files.items():

            prediction_file = os.path.join(
                MODEL_DIR,
                filename
            )

            if not os.path.exists(prediction_file):
                raise FileNotFoundError(prediction_file)

            predictions_df = pd.read_csv(prediction_file)

            required_columns = ["Actual", "Predicted"]

            if not all(
                col in predictions_df.columns
                for col in required_columns
            ):
                raise ValueError(
                    f"Invalid prediction file: {filename}"
                )

            if predictions_df.empty:
                raise ValueError(
                    f"Prediction file is empty: {filename}"
                )

            y_actual = predictions_df["Actual"]

            y_predicted = predictions_df["Predicted"]

            if y_actual.isnull().any() or y_predicted.isnull().any():
                raise ValueError(
                    f"Missing values found in {filename}"
                )

            # ----------------------------------
            # 2. CALCULATE METRICS
            # ----------------------------------

            mae = mean_absolute_error(
                y_actual,
                y_predicted
            )

            mse = mean_squared_error(
                y_actual,
                y_predicted
            )

            rmse = mse ** 0.5

            r2 = r2_score(
                y_actual,
                y_predicted
            )

            evaluation_results.append({

                "Model": model_name,

                "MAE": mae,

                "MSE": mse,

                "RMSE": rmse,

                "R2_Score": r2

            })

            logger.info(
                "%s evaluated successfully.",
                model_name
            )

        # --------------------------------------
        # 3. CREATE RESULTS DATAFRAME
        # --------------------------------------

        results_df = pd.DataFrame(evaluation_results)

        results_df = results_df.sort_values(
            by="RMSE",
            ascending=True
        )

        print("\n========== MODEL EVALUATION RESULTS ==========")

        print(results_df.to_string(index=False))

        # --------------------------------------
        # 4. SAVE EVALUATION REPORT
        # --------------------------------------

        report_file = os.path.join(
            REPORT_DIR,
            "evaluation_report.csv"
        )

        results_df.to_csv(
            report_file,
            index=False
        )

        # --------------------------------------
        # 5. IDENTIFY BEST MODEL
        # --------------------------------------

        best_model = results_df.iloc[0]

        print("\n========== BEST MODEL ==========")

        print("Model:", best_model["Model"])

        print("RMSE:", round(best_model["RMSE"], 4))

        print("MAE:", round(best_model["MAE"], 4))

        print("R2 Score:", round(best_model["R2_Score"], 4))

        if best_model["R2_Score"] < 0:

            print(
                "\nWARNING: All models may be performing "
                "worse than the mean-value baseline."
            )

        # --------------------------------------
        # 6. RMSE COMPARISON
        # --------------------------------------

        plt.figure(figsize=(9, 5))

        plt.bar(
            results_df["Model"],
            results_df["RMSE"]
        )

        plt.title("Regression Models - RMSE Comparison")

        plt.xlabel("Machine Learning Models")

        plt.ylabel("RMSE")

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                FIGURE_DIR,
                "rmse_comparison.png"
            ),
            dpi=300
        )

        plt.close()

        # --------------------------------------
        # 7. R2 COMPARISON
        # --------------------------------------

        plt.figure(figsize=(9, 5))

        plt.bar(
            results_df["Model"],
            results_df["R2_Score"]
        )

        plt.axhline(
            y=0,
            linestyle="--",
            linewidth=1
        )

        plt.title("Regression Models - R2 Score Comparison")

        plt.xlabel("Machine Learning Models")

        plt.ylabel("R2 Score")

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                FIGURE_DIR,
                "r2_comparison.png"
            ),
            dpi=300
        )

        plt.close()

        # --------------------------------------
        # 8. COMPLETION
        # --------------------------------------

        logger.info(
            "Evaluation report and visualizations saved."
        )

        print("\nEvaluation completed successfully.")

        print("\nReport saved:", report_file)

        print("\nFigures saved:", FIGURE_DIR)

        return results_df

    except Exception as error:

        logger.exception(
            "Model evaluation failed: %s",
            error
        )

        raise


# ==========================================
# MAIN EXECUTION
# ==========================================

if __name__ == "__main__":

    results = evaluate_models()

    print("\nReports saved in:", REPORT_DIR)