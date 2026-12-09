# CreditLens

Loan default prediction service: calibrated probability of default, a cost-based
APPROVE / REVIEW / REJECT decision and SHAP reason codes. Work in progress.

## Data leakage controls (draft)

- **Auxiliary tables are historical by construction.** Every `bureau`, `previous_application`
  and `installments_payments` record is dated relative to the current application
  (`DAYS_*` < 0 = before the application). The SQL aggregates in `sql/` therefore only use
  history that existed before the application date; nothing from after the decision is joined in.
- **Split first, then fit.** Train/val/test IDs are fixed once (stratified 70/15/15, seed 42).
  Imputers, scalers, encoders, SMOTE and the model are fit on TRAIN only, inside one sklearn
  Pipeline. Validation and test rows only ever go through `transform`.
- **Locked test set.** `load_split("test")` logs a warning, and `final_eval.py` refuses to
  score TEST a second time.
