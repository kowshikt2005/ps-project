"""German Credit dataset schema and safe defaults for the local demonstration."""

from __future__ import annotations

from typing import Final

UCI_DATASET_URL: Final = (
    "https://archive.ics.uci.edu/static/public/144/statlog+german+credit+data.zip"
)

RAW_COLUMNS: Final = [
    "checking_status",
    "duration_months",
    "credit_history",
    "purpose",
    "credit_amount",
    "savings_status",
    "employment",
    "installment_commitment",
    "personal_status_sex",
    "other_parties",
    "residence_since",
    "property_magnitude",
    "age",
    "other_payment_plans",
    "housing",
    "existing_credits",
    "job",
    "num_dependents",
    "own_telephone",
    "foreign_worker",
    "raw_class",
]

TARGET_MAP: Final = {"1": 0, "2": 1}
TARGET_COLUMN: Final = "risk_label"

NUMERIC_FEATURES: Final = (
    "duration_months",
    "credit_amount",
    "installment_commitment",
    "residence_since",
    "age",
    "existing_credits",
    "num_dependents",
)

CATEGORICAL_OPTIONS: Final = {
    "checking_status": ("A11", "A12", "A13", "A14"),
    "credit_history": ("A30", "A31", "A32", "A33", "A34"),
    "purpose": ("A40", "A41", "A42", "A43", "A44", "A45", "A46", "A47", "A48", "A49", "A410"),
    "savings_status": ("A61", "A62", "A63", "A64", "A65"),
    "employment": ("A71", "A72", "A73", "A74", "A75"),
    "personal_status_sex": ("A91", "A92", "A93", "A94", "A95"),
    "other_parties": ("A101", "A102", "A103"),
    "property_magnitude": ("A121", "A122", "A123", "A124"),
    "other_payment_plans": ("A141", "A142", "A143"),
    "housing": ("A151", "A152", "A153"),
    "job": ("A171", "A172", "A173", "A174"),
    "own_telephone": ("A191", "A192"),
    "foreign_worker": ("A201", "A202"),
}

FEATURE_LABELS: Final = {
    "checking_status": "Checking account status",
    "duration_months": "Loan duration (months)",
    "credit_history": "Credit history",
    "purpose": "Loan purpose",
    "credit_amount": "Credit amount",
    "savings_status": "Savings status",
    "employment": "Employment duration",
    "installment_commitment": "Installment commitment",
    "personal_status_sex": "Personal status and sex",
    "other_parties": "Other debtors or guarantors",
    "residence_since": "Years at current residence",
    "property_magnitude": "Property",
    "age": "Age",
    "other_payment_plans": "Other payment plans",
    "housing": "Housing",
    "existing_credits": "Existing credits at this bank",
    "job": "Job category",
    "num_dependents": "Number of dependents",
    "own_telephone": "Own telephone",
    "foreign_worker": "Foreign worker",
}

DEMO_APPLICANT: Final = {
    "checking_status": "A12",
    "duration_months": 24,
    "credit_history": "A34",
    "purpose": "A43",
    "credit_amount": 3000,
    "savings_status": "A62",
    "employment": "A73",
    "installment_commitment": 2,
    "personal_status_sex": "A93",
    "other_parties": "A101",
    "residence_since": 3,
    "property_magnitude": "A121",
    "age": 35,
    "other_payment_plans": "A143",
    "housing": "A152",
    "existing_credits": 1,
    "job": "A173",
    "num_dependents": 1,
    "own_telephone": "A192",
    "foreign_worker": "A201",
}


def format_feature_value(feature: str, value: str | int | float) -> str:
    """Create a stable display value used by evidence validation and claims."""

    if feature == "duration_months":
        return f"{value} months"
    return str(value)
