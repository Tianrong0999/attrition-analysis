import pandas as pd
import pytest
from src.load_data import clean_employee_data


def make_df(**overrides):
    base = {
        "employee_id": [1, 2],
        "department": ["Sales", None],
        "age": [30, 40],
        "monthly_income": [4000, None],
        "job_satisfaction": [2, None],
        "overtime": ["Yes", None],
        "travel_frequency": ["Frequent", None],
        "years_at_company": [2, 5],
        "attrition": [" yes ", "NO"],
    }
    base.update(overrides)
    return pd.DataFrame(base)


def test_clean_employee_data_raises_on_missing_required_column():
    df = make_df().drop(columns=["department"])
    with pytest.raises(ValueError):
        clean_employee_data(df)


def test_clean_employee_data_fills_missing_department_and_overtime():
    df = make_df()
    cleaned = clean_employee_data(df)

    assert cleaned.loc[1, "department"] == "Unknown"
    assert cleaned.loc[1, "overtime"] == "No"
    assert cleaned.loc[1, "travel_frequency"] == "Rarely"
    assert cleaned.loc[1, "job_satisfaction"] == 3


def test_clean_employee_data_fills_missing_income_with_median():
    df = make_df(monthly_income=[4000, None, 6000], employee_id=[1, 2, 3],
                  department=["Sales", "HR", "IT"], age=[30, 40, 50],
                  job_satisfaction=[2, 3, 4], overtime=["Yes", "No", "No"],
                  travel_frequency=["Frequent", "Rarely", "Rarely"],
                  years_at_company=[2, 5, 7], attrition=["Yes", "No", "No"])
    cleaned = clean_employee_data(df)

    assert cleaned.loc[1, "monthly_income"] == 5000.0


def test_clean_employee_data_normalizes_attrition_values():
    df = make_df()
    cleaned = clean_employee_data(df)

    assert cleaned.loc[0, "attrition"] == "Yes"
    assert cleaned.loc[1, "attrition"] == "No"
