import os
import sys
import re
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from dataclasses import dataclass
from src.exception import CustomException
from src.logger import logging
from src.utils import save_object

@dataclass
class DataTransformationConfig:
    scaler_path: str = os.path.join('artifacts', 'scaler.pkl')
    train_path: str = os.path.join('artifacts', 'train.parquet')      
    validation_path: str = os.path.join('artifacts', 'validation.parquet') 
    test_path: str = os.path.join('artifacts', 'test.parquet')         
    feature_columns_path: str = os.path.join('artifacts', 'feature_columns.pkl')

class DataTransformation:
    def __init__(self):
        self.transformation_config = DataTransformationConfig()

    # --- Clean column names ---

    def clean_column_names(self, df):
        """LightGBM rejects special JSON characters in column names (e.g. '/', ',')."""
        df.columns = [re.sub(r'[^A-Za-z0-9_]+', '_', str(col)) for col in df.columns]
        return df

    # --- Feature Engineering ---

    def create_features(self, df):
        logging.info("Creating engineered features")

        # --- Income/Credit related features
        if {
            'AMT_CREDIT','AMT_INCOME_TOTAL'}.issubset(df.columns):
            df['CREDIT_INCOME_RATIO'] = (df['AMT_CREDIT'] / (df['AMT_INCOME_TOTAL'] + 1))

        if {'AMT_ANNUITY', 'AMT_INCOME_TOTAL'}.issubset(df.columns):
            df['ANNUITY_INCOME_RATIO'] = (df['AMT_ANNUITY'] / (df['AMT_INCOME_TOTAL'] + 1))

        if {'AMT_CREDIT', 'AMT_ANNUITY'}.issubset(df.columns):
            df['CREDIT_ANNUITY_RATIO'] = (df['AMT_CREDIT'] / (df['AMT_ANNUITY'] + 1))

        # --- Income per family member ---
        if {'AMT_INCOME_TOTAL', 'CNT_FAM_MEMBERS'}.issubset(df.columns):
            df['INCOME_PER_FAMILY_MEMBER'] = (df['AMT_INCOME_TOTAL'] / (df['CNT_FAM_MEMBERS'] + 1))

        # --- Income per child
        if {'AMT_INCOME_TOTAL', 'CNT_CHILDREN'}.issubset(df.columns):
            df['INCOME_PER_CHILD'] = (df['AMT_INCOME_TOTAL'] / (df['CNT_CHILDREN'] + 1))

        # --- Employment duration in years ---
        if 'DAYS_EMPLOYED' in df.columns:
            df['EMPLOYED_YEARS'] = (-df['DAYS_EMPLOYED'] / 365)

        # --- Registration duration ----
        if 'DAYS_REGISTRATION' in df.columns:
            df['REGISTRATION_YEARS'] = (-df['DAYS_REGISTRATION'] / 365)

        # --- ID publish duration ---
        if 'DAYS_ID_PUBLISH' in df.columns:
            df['ID_PUBLISH_YEARS'] = (-df['DAYS_ID_PUBLISH'] / 365)

        # --- External source average ---
        ext_cols = [col for col in ['EXT_SOURCE_1', 'EXT_SOURCE_2', 'EXT_SOURCE_3'] if col in df.columns]
        if len(ext_cols) > 0:
            df['EXT_SOURCE_MEAN'] = (df[ext_cols].mean(axis=1))
            df['EXT_SOURCE_MIN'] = (df[ext_cols].min(axis=1))
            df['EXT_SOURCE_MAX'] = (df[ext_cols].max(axis=1))
            logging.info(f"Feature engineering completed." f"shape={df.shape}")
        return df

    # --- Main Transformation ----
        
    def initiate_data_transformation(self, cleaned_data_path: str):
        try:

            # --- Load cleaned dataset ---
            df = pd.read_csv(cleaned_data_path)
            logging.info(f"Loaded cleaned data: {df.shape}")

            # --- Clean column names ---
            df = self.clean_column_names(df)

            # --- Feature Engineering ---
            df = self.create_features(df)

            # --- Convert categoricals to native dtype (LightGBM handles these directly) ---
            categorical_cols = df.select_dtypes(include=['object', 'category', 'str']).columns.tolist()
            for col in categorical_cols:
                df[col] = df[col].astype('category')
            logging.info(f"Converted {len(categorical_cols)} columns to native categorical dtype")

            df = self.clean_column_names(df)

            # --- Save the EXACT category levels seen at training time ---
            # (needed at prediction time — a single-row dataframe would otherwise
            # only see 1 category per column, causing a train/predict mismatch)
            categorical_categories = {col: df[col].cat.categories.tolist() for col in categorical_cols}
            save_object(os.path.join('artifacts', 'categorical_categories.pkl'), categorical_categories)

            # --- Split features and target ---
            X = df.drop(columns=['TARGET', 'SK_ID_CURR'], errors='ignore')
            y = df['TARGET']

            # --- Train/Temporary(80%, 20%) split, stratified to preserve class imbalance ratio ---
            X_train, X_temp, y_train , y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

            # --- Validaation + Test split (10% validation, 10% test)
            X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp)

            logging.info(f"Split data: train={X_train.shape}")
            logging.info(f"Validation shape: {X_val.shape}")
            logging.info(f"Test shape: {X_test.shape}")

            # --- Log transform skewed money columns ---
            skewed_cols = ['AMT_INCOME_TOTAL', 'AMT_CREDIT', 'AMT_ANNUITY']
            existing_skewed_cols = [col for col in skewed_cols if col in X_train.columns]
            for col in existing_skewed_cols:
                X_train[f'{col}_LOG'] = np.log1p(X_train[col])
                X_val[f'{col}_LOG'] = np.log1p(X_val[col])
                X_test[f'{col}_LOG'] = np.log1p(X_test[col])

            # --- Drop original skewed columns ---

            X_train = X_train.drop(columns=existing_skewed_cols)
            X_val = X_val.drop(columns = existing_skewed_cols)
            X_test = X_test.drop(columns=existing_skewed_cols)

            # --- Scale numeric columns (fit ONLY on train, avoids data leakage) ---
            numeric_cols = ['AMT_INCOME_TOTAL_LOG','AMT_CREDIT_LOG','AMT_ANNUITY_LOG','AGE_YEARS','DAYS_EMPLOYED',
                'DAYS_BIRTH','DAYS_REGISTRATION','DAYS_ID_PUBLISH','DAYS_LAST_PHONE_CHANGE','EXT_SOURCE_1',
                'EXT_SOURCE_2','EXT_SOURCE_3','CNT_CHILDREN','CNT_FAM_MEMBERS','REGION_POPULATION_RELATIVE','HOUR_APPR_PROCESS_START']
            
            numeric_cols_to_scale = [col for col in numeric_cols if col in X_train.columns]
            scaler = StandardScaler()
            # Fit ONLY on training data
            X_train[numeric_cols_to_scale] = scaler.fit_transform(X_train[numeric_cols_to_scale])

            X_val[numeric_cols_to_scale] = scaler.transform(X_val[numeric_cols_to_scale])

            # Transform test data using the SAME scaler
            X_test[numeric_cols_to_scale] = scaler.transform(X_test[numeric_cols_to_scale])

            # --- Save scaler for prediction ---
            save_object('artifacts/scaler_columns.pkl', numeric_cols_to_scale)
            save_object(self.transformation_config.scaler_path, scaler)

            # --- Make sure feature order is identical ---

            X_val = X_val.reindex(columns= X_train.columns, fill_value=0)
            X_test = X_test.reindex(columns= X_train.columns, fill_value = 0)

            # --- Save feature column order (needed at prediction time) ----
            save_object(self.transformation_config.feature_columns_path, X_train.columns.tolist()) 

            # --- Create train/test DataFrames ---
            train_df = X_train.copy()
            train_df['TARGET'] = y_train.values

            validation_df = X_val.copy()
            validation_df['TARGET'] = y_val.values

            test_df = X_test.copy()
            test_df['TARGET'] = y_test.values

            # --- Create artifacts directory ---
            os.makedirs('artifacts', exist_ok=True)

            # --- Save train/test data (parquet preserves category dtype; CSV does not) ---
            train_df.to_parquet(self.transformation_config.train_path, index=False)
            validation_df.to_parquet(self.transformation_config.validation_path, index=False)
            test_df.to_parquet(self.transformation_config.test_path, index=False)

            logging.info("Data transformationn completed successfully")

            return (self.transformation_config.train_path, self.transformation_config.validation_path,
            self.transformation_config.test_path, self.transformation_config.scaler_path)

        except Exception as e:
            raise CustomException(e, sys)

        
