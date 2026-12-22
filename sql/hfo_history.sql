-- Daily US HFO sales for the years before the refresh. DATE parameters: start_date, end_date.
SELECT transaction_date, SUM(created_sales_net_amount) AS sales
FROM `{sales_table}`
WHERE retail_unit_code='US' AND range_offer='HFO'
AND transaction_date BETWEEN @start_date AND @end_date
AND line_type_code IN ('SALE','ADJ','DESC') GROUP BY 1 ORDER BY 1
