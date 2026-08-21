from src.pipeline.predict_pipeline import PredictPipeline


def make_applicant(ext_1 = 0.5, ext_2 = 0.5, ext_3 = 0.5, income=150000, credit = 500000):
    return {
        'AMT_INCOME_TOTAL': income,
        'AMT_CREDIT': credit,
        'AMT_ANNUITY': 25000,
        'EXT_SOURCE_1': ext_1,
        'EXT_SOURCE_2': ext_2,
        'EXT_SOURCE_3': ext_3,
        'AGE_YEARS': 40,
        'DAYS_BIRTH': -14600,
        'DAYS_EMPLOYED': -2000,
        'DAYS_REGISTRATION': -3000,
        'DAYS_ID_PUBLISH': -2000,
        'DAYS_LAST_PHONE_CHANGE': -500,
        'CNT_CHILDREN': 0,
        'CNT_FAM_MEMBERS': 2,
        'REGION_POPULATION_RELATIVE': 0.02,
        'HOUR_APPR_PROCESS_START': 10,
        'DAYS_EMPLOYED_ANOMALY': 0,
        'CODE_GENDER': 'M',
        'NAME_CONTRACT_TYPE': 'Cash loans',
        'FLAG_OWN_CAR': 'N',
        'FLAG_OWN_REALTY': 'Y',
        'NAME_TYPE_SUITE': 'Unaccompanied',
        'NAME_INCOME_TYPE': 'Working',
        'NAME_EDUCATION_TYPE': 'Higher education',
        'NAME_FAMILY_STATUS': 'Married',
        'NAME_HOUSING_TYPE': 'House / apartment',
        'OCCUPATION_TYPE': 'Laborers',
        'WEEKDAY_APPR_PROCESS_START': 'MONDAY',
        'ORGANIZATION_TYPE': 'Business Entity Type 3'
    }


def test_predict_returns_valid_output():
    pipeline = PredictPipeline()
    result = pipeline.predict(make_applicant)

    assert "default_probability" in result
    assert "is_default" in result
    assert 0 <= result["default_probability"] <= 1
    assert result["is_default"] in [0, 1]


def test_low_ext_source_increase_default_risk():
    """Lower EXT_SOURCE scores (worse credit history) should predict higher default risk."""
    pipeline = PredictPipeline()
    good_credit = pipeline.predict(make_applicant(ext_1=0.8, ext_2=0.8, ext_3=0.8))
    bad_credit = pipeline.predict(make_applicant(ext_1=0.1, ext_2=0.1, ext_3=0.1))

    assert bad_credit["default_probability"] > good_credit["default_probability"]