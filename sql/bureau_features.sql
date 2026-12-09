-- Credit Bureau history: one row per SK_ID_CURR.
-- DAYS_* are relative to the current application (negative = in the past),
-- so every record here predates the application.
SELECT
    SK_ID_CURR,
    COUNT(*)                                                    AS bureau_loan_count,
    SUM(CASE WHEN CREDIT_ACTIVE = 'Active' THEN 1 ELSE 0 END)   AS bureau_active_count,
    SUM(CASE WHEN CREDIT_ACTIVE = 'Closed' THEN 1 ELSE 0 END)   AS bureau_closed_count,
    AVG(DAYS_CREDIT)                                            AS bureau_avg_days_credit,
    -- fewest days before the application, i.e. the most recent bureau credit
    MAX(DAYS_CREDIT)                                            AS bureau_min_days_credit,
    MAX(CREDIT_DAY_OVERDUE)                                     AS bureau_max_overdue_days,
    MAX(CASE WHEN CREDIT_DAY_OVERDUE > 0 THEN 1 ELSE 0 END)     AS bureau_any_overdue,
    SUM(AMT_CREDIT_SUM_DEBT)                                    AS bureau_total_debt,
    SUM(AMT_CREDIT_SUM)                                         AS bureau_total_credit,
    SUM(AMT_CREDIT_SUM_DEBT) / NULLIF(SUM(AMT_CREDIT_SUM), 0)   AS bureau_debt_ratio,
    AVG(DAYS_CREDIT_ENDDATE - DAYS_CREDIT)                      AS bureau_avg_credit_duration
FROM bureau
GROUP BY SK_ID_CURR;
