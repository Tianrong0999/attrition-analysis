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


def test_attrition_rate_handles_no_leavers():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3],
            "department": ["Sales", "Sales", "HR"],
            "attrition": ["No", "No", "No"],
        }
    )
    assert attrition_rate(df) == 0.0


def test_attrition_rate_handles_all_leavers():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2],
            "department": ["Sales", "HR"],
            "attrition": ["Yes", "Yes"],
        }
    )
    assert attrition_rate(df) == 100.0


def test_attrition_by_department_returns_expected_columns():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["Yes", "No", "No", "Yes"],
        }
    )
    result = attrition_by_department(df)
    assert list(result.columns) == ["department", "employees", "leavers", "attrition_rate"]


def test_attrition_by_department_computes_rate_per_department():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "department": ["Sales", "Sales", "Sales", "HR", "HR", "HR"],
            "attrition": ["Yes", "Yes", "No", "Yes", "No", "No"],
        }
    )
    result = attrition_by_department(df).set_index("department")

    assert result.loc["Sales", "employees"] == 3
    assert result.loc["Sales", "leavers"] == 2
    assert result.loc["Sales", "attrition_rate"] == 66.67

    assert result.loc["HR", "employees"] == 3
    assert result.loc["HR", "leavers"] == 1
    assert result.loc["HR", "attrition_rate"] == 33.33


def test_attrition_by_department_sorts_by_rate_descending():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "department": ["Sales", "Sales", "HR", "HR"],
            "attrition": ["No", "No", "Yes", "No"],
        }
    )
    result = attrition_by_department(df)
    assert list(result["department"]) == ["HR", "Sales"]


def test_attrition_by_overtime_computes_rate_per_group():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4],
            "overtime": ["Yes", "Yes", "No", "No"],
            "attrition": ["Yes", "Yes", "Yes", "No"],
        }
    )
    result = attrition_by_overtime(df).set_index("overtime")

    assert result.loc["Yes", "employees"] == 2
    assert result.loc["Yes", "leavers"] == 2
    assert result.loc["Yes", "attrition_rate"] == 100.0

    assert result.loc["No", "employees"] == 2
    assert result.loc["No", "leavers"] == 1
    assert result.loc["No", "attrition_rate"] == 50.0


def test_average_income_by_attrition_computes_group_means():
    df = pd.DataFrame(
        {
            "attrition": ["Yes", "Yes", "No", "No"],
            "monthly_income": [4000, 5000, 8000, 10000],
        }
    )
    result = average_income_by_attrition(df).set_index("attrition")

    assert result.loc["Yes", "avg_monthly_income"] == 4500.0
    assert result.loc["No", "avg_monthly_income"] == 9000.0


def test_satisfaction_summary_computes_rate_within_each_group():
    # Regression test: attrition_rate must be leavers / group size, not
    # leavers / total company-wide leavers. Satisfaction level 1 has 100%
    # attrition (2 of 2 leave) even though satisfaction level 2 accounts for
    # more of the company's total leavers overall.
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3, 4, 5, 6],
            "job_satisfaction": [1, 1, 2, 2, 2, 2],
            "attrition": ["Yes", "Yes", "Yes", "Yes", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")

    assert result.loc[1, "total_employees"] == 2
    assert result.loc[1, "leavers"] == 2
    assert result.loc[1, "attrition_rate"] == 100.0

    assert result.loc[2, "total_employees"] == 4
    assert result.loc[2, "leavers"] == 2
    assert result.loc[2, "attrition_rate"] == 50.0


def test_satisfaction_summary_handles_group_with_no_leavers():
    df = pd.DataFrame(
        {
            "employee_id": [1, 2, 3],
            "job_satisfaction": [3, 3, 4],
            "attrition": ["No", "No", "No"],
        }
    )
    result = satisfaction_summary(df).set_index("job_satisfaction")

    assert result.loc[3, "attrition_rate"] == 0.0
    assert result.loc[4, "attrition_rate"] == 0.0
