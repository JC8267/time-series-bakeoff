-- Daily US HFO sales, units and orders by market and channel. DATE parameters: start_date, end_date.
SELECT transaction_date, sub_market_no, sales_channel,
SUM(IF(line_type_code IN ('SALE','ADJ','DESC'),created_sales_net_amount,0)) AS sales,
SUM(IF(line_type_code IN ('SALE','ADJ','DESC'),created_net_quantity,0)) AS units,
COUNT(DISTINCT IF(line_type_code='SALE',unique_transaction_identifier,NULL)) AS orders,
SUM(created_sales_net_amount) AS all_sales,
SUM(created_net_quantity) AS all_units
FROM `{sales_table}`
WHERE retail_unit_code='US' AND range_offer='HFO'
AND transaction_date BETWEEN @start_date AND @end_date
GROUP BY 1,2,3
