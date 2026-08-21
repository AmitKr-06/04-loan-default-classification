import os
import sys
import numpy as np
import pandas as pd


from src.exception import CustomException
from src.logger import logging
from dataclasses import dataclass


@dataclass
class DataIngestionConfig:
    raw_data_path: str = os.path.join('artifacts', 'raw.csv')
    cleaned_data_path: str = os.path.join('artifacts', 'cleaned.csv')


class DataIngestion:
    def __init__(self):
        self.ingestion_config = DataIngestionConfig()


    def create_ingestion_features(self, df):
        """Feature creation that must be identical between training ingestion and prediction."""
        if 'DAYS_EMPLOYED' in df.columns:
            df['DAYS_EMPLOYED_ANOMALY'] = (df['DAYS_EMPLOYED'] == 365243).astype(int)
            df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].replace(365243, np.nan)
            df['DAYS_EMPLOYED'] = df['DAYS_EMPLOYED'].fillna(df['DAYS_EMPLOYED'].median())
        if 'DAYS_BIRTH' in df.columns:
            df['AGE_YEARS'] = -df['DAYS_BIRTH'] / 365
        return df
    
    def initiate_data_ingestion(self, source_path: str):
        logging.info("Starting data Ingestion")
        try:
            # --- Load raw dataset ---
            df = pd.read_csv(source_path)
            logging.info(f"Read raw dataset with shape {df.shape}")

            # --- Save raw dataset ---
            os.makedirs(os.path.dirname(self.ingestion_config.raw_data_path),exist_ok=True)
            df.to_csv(self.ingestion_config.raw_data_path, index=False)

            # -----   Clean Dataset   -----
            # --- Step 1: Drop columns with > 45% missing values ---
            # (Property/building detail columns - confirmed via VIF/correlation to be
            # both redundant with each other AND weakly predictive of TARGET)

            missing_pct = (df.isnull().sum() / len(df))* 100
            cols_to_drop = missing_pct[missing_pct > 45].index.tolist()

            # Never drop EXT_SOURCE columns — they are the strongest predictors in this
            # dataset despite high missingness. Let LightGBM use them directly (raw NaN).
            protected_cols = ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3']
            cols_to_drop = [c for c in cols_to_drop if c not in protected_cols]

            df = df.drop(columns=cols_to_drop)
            logging.info(f"Dropped {len(cols_to_drop)} columns with >45% missing values")

            # --- Step 2: Drop low-variance FLAG_DOCUMENT columns ---
            # (Only FLAG_DOCUMENT_3 showed meningful variance during EDA)

            flag_docs_to_drop = [f"FLAG_DOCUMENT_{i}" for i in [2, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21]]
            flag_docs_to_drop = [c for c in flag_docs_to_drop if c in df.columns]
            df = df.drop(columns=flag_docs_to_drop)
            logging.info(f"Dropped {len(flag_docs_to_drop)} low-variance FLAG_DOCUMENT columns")

            # --- Steep 3: Fix known AMT_INCOME_TOTAL outliers ---
            # (A handful of rows absurd income values, e.g. 117,000,000 - data errors)
            
            before_rows = df.shape[0]
            df = df[df['AMT_INCOME_TOTAL'] < 101_000_000]
            logging.info(f"Removed {before_rows - df.shape[0]} rows with extreme AMT_INCOME_TOTAL outliers")

            # --- Step 4: Fix the DAYS_EMPLOYED anomaly (365243 placeholder value) ---
            # (Represents unemployed/retired applicants - preserved as a separate flag)

            df = self.create_ingestion_features(df)

            # --- Step 6 : Drop AMT_GOODS_PRICE (severe multicollinearity with AMT_CREDIT, VIF~39) ---
            if 'AMT_GOODS_PRICE' in df.columns:
                df = df.drop(columns=['AMT_GOODS_PRICE'])

            # --- Step 7: Fill remaining missing values ---
            # Categorical: Fill with 'Unknown' (preserves the fact that data wasn't provided)

            categorical_fills = {
                'OCCUPATION_TYPE': 'Unknown', 'NAME_TYPE_SUITE': 'Unknown',
                'HOUSETYPE_MODE': 'Unknown', 'WALLSMATERIAL_MODE': 'Unknown',
                'EMERGENCYSTATE_MODE': 'Unknown'
            }

            for col, fill_value in categorical_fills.items():
                if col in df.columns:
                    df[col] = df[col].fillna(fill_value)

            # Numeric: fill with median (low missingness, safe to impute normally)
            numeric_fills = ['AMT_REQ_CREDIT_BUREAU_WEEK', 'AMT_REQ_CREDIT_BUREAU_MON',
                  'AMT_REQ_CREDIT_BUREAU_HOUR', 'AMT_REQ_CREDIT_BUREAU_YEAR',
                  'AMT_REQ_CREDIT_BUREAU_QRT', 'AMT_REQ_CREDIT_BUREAU_DAY',
                  'AMT_ANNUITY', 'CNT_FAM_MEMBERS', 'DAYS_LAST_PHONE_CHANGE',
                  'OWN_CAR_AGE', 'DEF_30_CNT_SOCIAL_CIRCLE', 'DEF_60_CNT_SOCIAL_CIRCLE',
                  'OBS_30_CNT_SOCIAL_CIRCLE', 'OBS_60_CNT_SOCIAL_CIRCLE']
            for col in numeric_fills:
                if col in df.columns:
                    df[col] = df[col].fillna(df[col].median())

            # --- Reset index ---
            df = df.reset_index(drop=True)
            logging.info(f"Final cleaned dataset shape: {df.shape}, missing values: {df.isnull().sum().sum()}")

            # --- Save cleaned dataset ---
            df.to_csv(self.ingestion_config.cleaned_data_path, index=False)
            logging.info("Data ingestion completed successfully")

            return self.ingestion_config.cleaned_data_path

        except Exception as e:
            raise CustomException(e, sys)


if __name__ == "__main__":
    obj = DataIngestion()
    cleaned_path = obj.initiate_data_ingestion("data/raw/application_train.csv")
    print("Cleaned data saved at:", cleaned_path)