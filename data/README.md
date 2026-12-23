# Data directory

Place the authorized borrower dataset here as `loan_data.csv`.

Expected columns:
- `annual_inc`
- `loan_amnt`
- `int_rate`
- `dti`
- `emp_length`
- `revol_util`
- `loan_status` (0 = Good Loan, 1 = Bad Loan)

The dataset is intentionally excluded from version control. Do not commit confidential, personal, or borrower-level records. Confirm target-label mapping and data authorization before running the modelling pipeline.
