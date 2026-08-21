import sys
from src.exception import CustomException
from src.logger import logging

from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation
from src.components.model_trainer import ModelTrainer
from src.components.model_evaluation import ModelEvaluation


class TrainingPipeline:
    def run_pipeline(self, raw_data_path: str):
        try:
            logging.info("==== TRAINING PIPELINE STARTED ====")

            # --- DATA INGESTION ---
            ingestion = DataIngestion()
            cleaned_path = (ingestion.initiate_data_ingestion(raw_data_path))

            # --- DATA TRANSFORMATION ---
            transformation = DataTransformation()
            train_path, validation_path, test_path, scaler_path = transformation.initiate_data_transformation(cleaned_path)

            # --- MODEL TRAINING ---
            trainer = ModelTrainer()
            model_path = trainer.initiate_model_training(train_path, validation_path)

            # --- MODEL EVALUATION ---
            evaluator = ModelEvaluation()
            results = evaluator.evaluate(train_path, validation_path, test_path)

            logging.info("==== TRAINING PIPELINE COMPLETED ====")

            # --- Print results ---
            print("Model saved at:", model_path)
            print(f"Test ROC-AUC: "f"{results['test_auc']:.4f}")

            print(f"Test PR-AUC: "f"{results['test_pr_auc']:.4f}")

            print(f"Best Threshold: "f"{results['best_threshold']:.2f}")

            print(f"Test Precision: "f"{results['test_precision']:.4f}")
            print(f"Test Recall: "f"{results['test_recall']:.4f}")

            print(f"Test F1: "f"{results['test_f1']:.4f}")
            print("\nClassification Report:")

            print(results['classification_report'])

            print("\nConfusion Matrix:")

            print(results['confusion_matrix'])

            return model_path, results

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    data_path = sys.argv[1] if len(sys.argv) > 1 else "data/raw/application_train.csv"
    pipeline = TrainingPipeline()
    pipeline.run_pipeline(data_path)