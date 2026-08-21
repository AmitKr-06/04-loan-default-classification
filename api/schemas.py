from pydantic import BaseModel, Field, validator
from typing import Optional
import re


class ApplicantInput(BaseModel):
    # Numeric fields with validation
    AMT_INCOME_TOTAL: float = Field(..., gt=0, description="Total income amount")
    AMT_CREDIT: float = Field(..., gt=0, description="Credit amount")
    AMT_ANNUITY: float = Field(..., gt=0, description="Annuity amount")
    EXT_SOURCE_1: float = Field(..., ge=0, le=1, description="External source 1 score (0-1)")
    EXT_SOURCE_2: float = Field(..., ge=0, le=1, description="External source 2 score (0-1)")
    EXT_SOURCE_3: float = Field(..., ge=0, le=1, description="External score 3 (0-1)")
    AGE_YEARS: float = Field(..., gt=0, le=120, description="Age in years")
    DAYS_BIRTH: int = Field(..., description="Days since birth (negative)")
    DAYS_EMPLOYED: int = Field(..., description="Days employed (negative)")
    DAYS_REGISTRATION: int = Field(..., description="Days since registration")
    DAYS_ID_PUBLISH: int = Field(..., description="Days since ID published")
    DAYS_LAST_PHONE_CHANGE: int = Field(..., description="Days since last phone change")
    CNT_CHILDREN: int = Field(..., ge=0, le=20, description="Number of children")
    CNT_FAM_MEMBERS: int = Field(..., ge=1, le=50, description="Number of family members")
    REGION_POPULATION_RELATIVE: float = Field(..., ge=0, le=1, description="Region population relative")
    HOUR_APPR_PROCESS_START: int = Field(..., ge=0, le=23, description="Hour of application (0-23)")
    DAYS_EMPLOYED_ANOMALY: int = Field(..., ge=0, le=1, description="Days employed anomaly flag")

    # Categorical fields
    CODE_GENDER: str = Field(..., description="Gender code (M/F)")
    NAME_CONTRACT_TYPE: str = Field(..., description="Contract type")
    FLAG_OWN_CAR: str = Field(..., description="Own car flag (Y/N)")
    FLAG_OWN_REALTY: str = Field(..., description="Own ralty flag (Y/N)")
    NAME_TYPE_SUITE: str = Field(..., description="Type of suite")
    NAME_INCOME_TYPE: str = Field(..., description="Income type")
    NAME_EDUCATION_TYPE: str = Field(..., description="Education type")
    NAME_FAMILY_STATUS: str = Field(..., description="Family status")
    NAME_HOUSING_TYPE: str = Field(..., description="Housing type")
    OCCUPATION_TYPE: str = Field(..., description="Occupation type")
    WEEKDAY_APPR_PROCESS_START: str = Field(..., description="Weekday of application")
    ORGANIZATION_TYPE: str = Field(..., description="Organization type")

# Custom validators
@validator('CODE_GENDER')
def validate_gender(cls, v):
    if v not in ['M', 'F']:
        raise ValueError('CODE_GENDER mus be M or F')
    return v

@validator('DAYS_BIRTH', 'DAYS_EMPLOYED')
def validate_negative_days(cls, v):
    if v > 0:
        raise ValueError('DAYS_BIRTH and DAYS_EMPLOYED should be negative values')
    return v

@validator('WEEKDAY_APPAR_PROCESS_START')
def validate_weekday(cls, v):
    valid_days = ['MONDAY', 'TUESDAY', 'WEDNESDAY', 'THURSDAY', 'FRIDAY', 'SATURDAY', 'SUNDAY']
    if v.upper() not in valid_days:
        raise ValueError(f"Invalid weekday. Must be one of {valid_days}")
    return v.upper()

class Config:
    schema_extra = {
        "example": {
            'AMT_INCOME_TOTAL': 5000.0,
            'AMT_CREDIT': 200000.0,
            'AMT_ANNUITY': 50000.0,
            "EXT_SOURCE_1": 0.1,
                "EXT_SOURCE_2": 0.1,
                "EXT_SOURCE_3": 0.1,
                "AGE_YEARS": 45.0,
                "DAYS_BIRTH": -16425,
                "DAYS_EMPLOYED": -1000,
                "DAYS_REGISTRATION": -5000,
                "DAYS_ID_PUBLISH": -3000,
                "DAYS_LAST_PHONE_CHANGE": -1000,
                "CNT_CHILDREN": 3,
                "CNT_FAM_MEMBERS": 5,
                "REGION_POPULATION_RELATIVE": 0.5,
                "HOUR_APPR_PROCESS_START": 10,
                "DAYS_EMPLOYED_ANOMALY": 0,
                "CODE_GENDER": "F",
                "NAME_CONTRACT_TYPE": "Cash loans",
                "FLAG_OWN_CAR": "N",
                "FLAG_OWN_REALTY": "Y",
                "NAME_TYPE_SUITE": "Unaccompanied",
                "NAME_INCOME_TYPE": "Pensioner",
                "NAME_EDUCATION_TYPE": "Secondary",
                "NAME_FAMILY_STATUS": "Single",
                "NAME_HOUSING_TYPE": "Rented",
                "OCCUPATION_TYPE": "Laborers",
                "WEEKDAY_APPR_PROCESS_START": "MONDAY",
                "ORGANIZATION_TYPE": "Other"
        }
    }


class DefaultPredictionOutput(BaseModel):
    default_probability: float = Field(..., ge=0, le=1, description="Probability of default (0-1)")
    threshold_used: float = Field(..., ge=0, le=1, description="Classification threshold used")
    is_default: int = Field(..., ge=0, le=1, description="Default flag (1=Default, 0=No Default)")
    processing_time: Optional[float] = Field(None, description="Processing time in seconds")