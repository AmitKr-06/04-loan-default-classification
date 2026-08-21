import sys
import numpy as np
import pandas as pd

from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix,average_precision_score,precision_score, recall_score, f1_score

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object, save_object

class ModelEvaluation:
    def __init__(self):
        self.model_path = "artifacts/lgbm_model.pkl"
            

    def evaluate(self, train_path: str,validation_path: str, test_path: str):
        try:

            # --- Load train/test data ---
            train_df = pd.read_parquet(train_path)
            validation_df = pd.read_parquet(validation_path)
            test_df = pd.read_parquet(test_path)

            # --- Separate features and target ---
            # --- Train ---
            X_train = train_df.drop(columns=['TARGET'])
            y_train = train_df['TARGET']

            # --- Validation ---

            X_val = validation_df.drop(columns=['TARGET'])
            y_val = validation_df['TARGET']

            # --- Test ---
            X_test = test_df.drop(columns=['TARGET'])
            y_test = test_df['TARGET']

            # --- Ensure same feature order ---
            X_val = X_val.reindex(columns=X_train.columns, fill_value=0)
            X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

            # --- Load trained model ---
            model = load_object(self.model_path)

            # --- Prediction Probabilities ---
            
            y_proba_train = model.predict_proba(X_train)[:, 1]
            y_proba_val = model.predict_proba(X_val)[:, 1]
            y_proba_test = model.predict_proba(X_test)[:, 1]

            # --- ROC-AUC ---
            train_auc = roc_auc_score(y_train, y_proba_train)
            val_auc = roc_auc_score(y_val, y_proba_val)
            test_auc = roc_auc_score(y_test, y_proba_test)

            # --- PR-SUC ---
            val_pr_auc = average_precision_score(y_val, y_proba_val)
            test_pr_auc = average_precision_score(y_test, y_proba_test)


            # --- Find best threshold on VALIDATION ---
            thresholds = np.arange(0.05, 0.96, 0.01)
            threshold_results = []

            for threshold in thresholds:
                y_pred_val = (y_proba_val >= threshold).astype(int)
                precision = precision_score(y_val, y_pred_val, zero_division=0)
                recall = recall_score(y_val, y_pred_val, zero_division=0)
                f1 = f1_score(y_val, y_pred_val, zero_division=0)

                threshold_results.append({"threshold": threshold, "precision": precision, "recall": recall, "f1": f1})

            # --- Select threshold: prioritize recall >= 60%, then maximize precision ---
            # (This block is now OUTSIDE the for loop - only runs once, after all thresholds are tested)
            min_recall = 0.60
            qualifying_thresholds = [r for r in threshold_results if r["recall"] >= min_recall]

            if qualifying_thresholds:
                best_threshold_result = max(qualifying_thresholds, key=lambda x: x["precision"])
            else:
                best_threshold_result = max(threshold_results, key=lambda x: x["recall"])  # fallback if none reach 60%

            best_threshold = best_threshold_result["threshold"]
            best_val_precision = best_threshold_result["precision"]
            best_val_recall = best_threshold_result["recall"]
            best_val_f1 = best_threshold_result["f1"]
            save_object('artifacts/best_threshold.pkl', best_threshold)
            logging.info(f"Saved best_threshold: {best_threshold}")

            # --- Final TEST prediction ---
            # Important: Threshold was selected using validation

            y_pred_test = (y_proba_test >= best_threshold).astype(int)

            # --- Final Test metrics ---

            test_precision = precision_score(y_test, y_pred_test, zero_division=0)

            test_recall = recall_score(y_test, y_pred_test, zero_division=0)

            test_f1 = f1_score(y_test, y_pred_test, zero_division=0)

            # --- Classification report ---
            report = classification_report(y_test, y_pred_test, zero_division=0)

            # --- Confusion Matrix ---
            cm = confusion_matrix(y_test, y_pred_test)

            # --- Logging ---
            logging.info(f"Train ROC-AUC:" f"{train_auc:.4f}")
            logging.info(f"Validation ROC-AUC:" f"{val_auc:.4f}")
            logging.info(f"Test ROC-AUC:" f"{test_auc:.4f}")
            logging.info(f"Validation PR-AUC:" f"{val_pr_auc:.4f}")
            logging.info(f"Test PR-AUC:" f"{test_pr_auc:.4f}")
            logging.info(f"Best validation threshold:" f"{best_threshold:.2f}")
            logging.info(f"Validation F1:" f"{best_val_f1:.4f}")
            logging.info(f"Test Precision:" f"{test_precision:.4f}")
            logging.info(f"Test Recall:" f"{test_recall:.4f}")
            logging.info(f"Test F1:" f"{test_f1:.4f}")
            logging.info(f"Classification Report:\n" f"{report}")
            logging.info(f"Confusion Matrix:\n" f"{cm}")

        
            return{
                "train_auc": train_auc,

                "val_auc": val_auc,

                "test_auc": test_auc,

                "val_pr_auc": val_pr_auc,

                "test_pr_auc": test_pr_auc,

                "best_threshold": best_threshold,

                "val_precision": best_val_precision,

                "val_recall": best_val_recall,

                "val_f1": best_val_f1,

                "test_precision": test_precision,

                "test_recall": test_recall,

                "test_f1": test_f1,

                "classification_report": report,

                "confusion_matrix": cm
            }

        except Exception as e:
            raise CustomException(e, sys)