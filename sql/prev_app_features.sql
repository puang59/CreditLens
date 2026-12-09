-- Previous Home Credit applications: one row per SK_ID_CURR.
SELECT
    SK_ID_CURR,
    COUNT(*)                                                                 AS prev_app_count,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Approved' THEN 1.0 ELSE 0.0 END)   AS prev_approved_ratio,
    AVG(CASE WHEN NAME_CONTRACT_STATUS = 'Refused'  THEN 1.0 ELSE 0.0 END)   AS prev_refused_ratio,
    AVG(AMT_APPLICATION)                                                     AS prev_avg_amt_application,
    AVG(AMT_APPLICATION / NULLIF(AMT_CREDIT, 0))                             AS prev_avg_app_credit_ratio,
    MAX(DAYS_DECISION)                                                       AS prev_days_since_last_decision
FROM previous_application
GROUP BY SK_ID_CURR;
