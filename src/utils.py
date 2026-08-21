import os
import sys
import joblib


from src.logger import logging
from src.exception import CustomException


def save_object(file_path, obj):
    """Save a plain Python objects (scaler, threshold value, etc.) using joblib"""
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        joblib.dump(obj, file_path)
        logging.info(f"Object saved successfully at {file_path}")


    except Exception as e:
        raise CustomException(e, sys)


def load_object(file_path):
    """Loads a plain Python object (scaler, threshold value, etc.) using joblib."""
    try:
        return joblib.load(file_path)

    except Exception as e:
        raise CustomException(e, sys)