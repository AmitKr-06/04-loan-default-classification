import os 
import sys
import re
import pandas as pd

from lightgbm import LGBMClassifier, early_stopping, log_evaluation
from dataclasses import dataclass

from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class ModelTrainerConfig:
    trained_model_path: str = os.path.join('artifacts', 'lgbm_model.pkl')


class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def clean_column_names(self, df):          # ADD this method here, inside the class
        """LightGBM rejects special JSON characters in column names."""
        df.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', str(col)) for col in df.columns]
        return df


    def initiate_model_training(self, train_path: str, validation_path: str):
        try:

            # --- Load training data ---
            train_df = pd.read_parquet(train_path)
            validation_df = pd.read_parquet(validation_path)

            train_df = self.clean_column_names(train_df)
            validation_df = self.clean_column_names(validation_df)

            logging.info("Loaded training & validation data")
            
            
            # --- Separate features and target ---
            X_train = train_df.drop(columns=['TARGET'])
            y_train = train_df['TARGET']

            X_val = validation_df.drop(columns=['TARGET'])
            y_val = validation_df['TARGET']

            # --- Make sure columns match ---
            X_val = X_val.reindex(columns=X_train.columns, fill_value=0)

            # --- Class Imbalance ---

            scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()
            logging.info(f"scale_pos_weight = {scale_pos_weight}")

            # --- LightGBM ---
            model = LGBMClassifier(n_estimators=3000,
                                   learning_rate=0.01,
                                   num_leaves=31,
                                   max_depth=6,
                                   min_child_samples=100,
                                   subsample=0.8,
                                   colsample_bytree=0.8,
                                   reg_alpha=0.1,
                                   reg_lambda=1.0,
                                   scale_pos_weight=scale_pos_weight, 
                                   random_state=42, n_jobs=-1)

                       # --- Identify categorical columns (native dtype, set during transformation) ---
            cat_cols = X_train.select_dtypes(include='category').columns.tolist()

            # --- Train model ---
            model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                eval_metric='auc',
                categorical_feature=cat_cols,
                callbacks=[
                    early_stopping(stopping_rounds=100, verbose=True, first_metric_only=True),
                    log_evaluation(period=50)
                ]
            )

            # --- Save model ---
            save_object(self.model_trainer_config.trained_model_path, model)
            logging.info("Model training completed successfully")

            return self.model_trainer_config.trained_model_path

        except Exception as e:
            raise CustomException(e, sys)