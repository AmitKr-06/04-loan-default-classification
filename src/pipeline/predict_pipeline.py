import os
import sys
import pandas as pd
import numpy as np

from src.exception import CustomException
from src.logger import logging
from src.utils import load_object
from src.components.data_ingestion import DataIngestion
from src.components.data_transformation import DataTransformation


class PredictPipeline:
    def __init__(self):
        self.model_path = "artifacts/lgbm_model.pkl"
        self.scaler_path = "artifacts/scaler.pkl"
        self.scaler_columns_path = "artifacts/scaler_columns.pkl"
        self.feature_columns_path = "artifacts/feature_columns.pkl"
        self.threshold_path = "artifacts/best_threshold.pkl"

    def predict(self, applicant: dict) -> dict:
        """
        applicant: dict with the same raw fields as the cleaned dataset (AMT_INCOME_TOTAL, AMT_ANNUITY, EXT_SOURCE_1/2/3,
        CODE_GENDER, NAME_EDUCATION_TYPE, etc.)
        """
        try:
            model = load_object(self.model_path)
            scaler = load_object(self.scaler_path)
            feature_columns = load_object(self.feature_columns_path)
            threshold = load_object(self.threshold_path)

            df = pd.DataFrame([applicant])

            transformer = DataTransformation()
            ingestion = DataIngestion()

            # Reuse the SAME cleaning/feature-engineering logic as training
            df = transformer.clean_column_names(df)

            # Same ingestion-side features as training (single source of truth)
            df = ingestion.create_ingestion_features(df)

            # --- Convert categoricals to native dtype (same as training) ---
            categorical_categories = load_object(os.path.join('artifacts', 'categorical_categories.pkl'))
            for col, categories in categorical_categories.items():
                if col not in df.columns:
                    df[col] = np.nan
                df[col] = pd.Categorical(df[col], categories=categories)

            df = transformer.create_features(df)

            # Log transform skewed money columns
            skewed_cols = ['AMT_INCOME_TOTAL','AMT_CREDIT','AMT_ANNUITY']
            for col in skewed_cols:
                if col in df.columns:
                    df[f'{col}_LOG'] = np.log1p(df[col])

            df = df.drop(columns=[c for c in skewed_cols if c in df.columns])

                        # Scale numeric columns using the saved (train-fitted) scaler.
            # Load the exact column list used at training time — single source
            # of truth, avoids drift between training and prediction.
            numerical_cols_to_scale = load_object(self.scaler_columns_path)
            numerical_cols_to_scale = [c for c in numerical_cols_to_scale if c in df.columns]
            if numerical_cols_to_scale:
                df[numerical_cols_to_scale] = scaler.transform(df[numerical_cols_to_scale])

            # Force EXACT same set/order as training
            df = df.reindex(columns=feature_columns, fill_value=0)

            proba_default = model.predict_proba(df)[0, 1]
            is_default = int(proba_default >= threshold)

            logging.info(f"Predicted made: proba={proba_default:.4f}, threshold={threshold:.2f}, is_default={is_default}")


            return {
                "default_probability": round(float(proba_default), 4),
                "threshold_used": round(float(threshold), 2),
                "is_default": is_default
            }

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    # Quick manual test with a sample applicant
    sample_applicant = {
        'AMT_INCOME_TOTAL': 150000,
        'AMT_CREDIT': 500000,
        'AMT_ANNUITY': 25000,
        'AMT_GOODS_PRICE': 450000,
        'EXT_SOURCE_1': 0.5,
        'EXT_SOURCE_2': 0.5,
        'EXT_SOURCE_3': 0.5,
        'DAYS_BIRTH': -12000,
        'DAYS_EMPLOYED': -2000,
        'DAYS_REGISTRATION': -3000,
        'DAYS_ID_PUBLISH': -1500,
        'DAYS_LAST_PHONE_CHANGE': -500,
        'CNT_CHILDREN': 0,
        'CNT_FAM_MEMBERS': 2,
        'REGION_POPULATION_RELATIVE': 0.02,
        'HOUR_APPR_PROCESS_START': 10,
        'CODE_GENDER': 'M',
        'NAME_EDUCATION_TYPE': 'Higher education',
        'NAME_INCOME_TYPE': 'Working',
        'NAME_FAMILY_STATUS': 'Married',
        'NAME_HOUSING_TYPE': 'House / apartment',
        'OCCUPATION_TYPE': 'Laborers',
        'FLAG_OWN_CAR': 'Y',
        'FLAG_OWN_REALTY': 'Y',
    }

    pipeline = PredictPipeline()
    result = pipeline.predict(sample_applicant)
    print(result)