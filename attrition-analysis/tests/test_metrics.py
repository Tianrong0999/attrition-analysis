import pandas as pd
from src.metrics import (
    attrition_rate,
    attrition_by_department,
    attrition_by_overtime,
    average_income_by_attrition,
    satisfaction_summary,
)


def test_attrition_rate_returns_expected_percent():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    assert attrition_rate(df) == 50.0


def test_attrition_by_department_computes_rate_within_each_department():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5],
            "department": ["Sales", "Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "Yes", "No", "No", "No"],
        }
    )
    result = attrition_by_department(df).set_index("department")
    assert list(result.reset_index().columns) == ["department", "employees", "leavers", "attrition_rate"]
    assert result.loc["Sales", "attrition_rate"] == 66.67
    assert result.loc["HR", "attrition_rate"] == 0.0


def test_attrition_by_department_sorts_highest_rate_first():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "HR", "HR", "HR"],
            "attrition": ["Yes", "Yes", "No", "No"],
        }
    )
    result = attrition_by_department(df)
    assert result.iloc[0]["department"] == "Sales"


def test_attrition_by_overtime_computes_rate_within_each_group():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "overtime": ["Yes", "Yes", "No", "No"],
            "attrition": ["Yes", "No", "No", "No"],
        }
    )
    result = attrition_by_overtime(df).set_index("overtime")
    assert result.loc["Yes", "attrition_rate"] == 50.0
    assert result.loc["No", "attrition_rate"] == 0.0


def test_average_income_by_attrition_computes_group_means():
    df = pd.DataFrame(
        {
            "attrition": ["Yes", "Yes", "No", "No"],
            "monthly_income": [4000, 6000, 5000, 7000],
        }
    )
    result = average_income_by_attrition(df).set_index("attrition")
    assert result.loc["Yes", "avg_monthly_income"] == 5000.0
    assert result.loc["No", "avg_monthly_income"] == 6000.0


def test_satisfaction_summary_computes_rate_within_each_group():
    # Regression test: attrition_rate must be leavers / group size, not
    # leavers / total company-wide leavers. With these group sizes, the old
    # "leavers / total leavers" bug would report 66.67% / 33.33% instead of
    # the correct 50% / 50%, so this fails under the bug and passes fixed.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 1, 1, 2, 2],
            "attrition": ["Yes", "Yes", "No", "No", "Yes", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")
    assert result.loc[1, "attrition_rate"] == 50.0
    assert result.loc[2, "attrition_rate"] == 50.0
