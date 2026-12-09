-- Repayment behaviour on previous credits: one row per SK_ID_CURR.
-- A NULL DAYS_ENTRY_PAYMENT (no payment recorded) stays NULL: it is NOT treated as on-time.
-- DuckDB's GREATEST() ignores NULL arguments, so NULLs are guarded explicitly.
WITH pay AS (
    SELECT
        SK_ID_CURR,
        SK_ID_PREV,
        DAYS_ENTRY_PAYMENT - DAYS_INSTALMENT AS days_late,
        AMT_INSTALMENT - AMT_PAYMENT         AS amt_short,
        ROW_NUMBER() OVER (PARTITION BY SK_ID_CURR ORDER BY DAYS_INSTALMENT DESC) AS recency_rank
    FROM installments_payments
),
clean AS (
    SELECT
        *,
        CASE WHEN days_late IS NULL THEN NULL ELSE GREATEST(days_late, 0) END AS days_late_pos,
        CASE WHEN days_late IS NULL THEN NULL
             WHEN days_late > 0 THEN 1.0 ELSE 0.0 END                         AS is_late,
        CASE WHEN amt_short IS NULL THEN NULL ELSE GREATEST(amt_short, 0) END AS amt_short_pos
    FROM pay
)
SELECT
    SK_ID_CURR,
    AVG(days_late_pos)                                         AS inst_avg_days_late,
    MAX(days_late)                                             AS inst_max_days_late,
    AVG(is_late)                                               AS inst_late_ratio,
    AVG(CASE WHEN recency_rank <= 12 THEN days_late_pos END)   AS inst_avg_days_late_last12,
    SUM(amt_short_pos)                                         AS inst_total_underpaid,
    COUNT(*)                                                   AS inst_count
FROM clean
GROUP BY SK_ID_CURR;
