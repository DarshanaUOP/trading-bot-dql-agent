# DCA Calculator

## Sample Query
Sample Query to extract test data from Database (collected from binance API response)

```
SELECT 
	oh.order_id ,
	oh.update_time ,
	oh.symbol ,
	IF(oh.price = 0, (oh.cummulative_quote_qty / oh.executed_qty), oh.price) AS price,
    IF(oh.cummulative_quote_qty = 0, (oh.price * oh.orig_qty), oh.cummulative_quote_qty) AS cost,
	oh.side ,
	oh.status ,
	oh.`type` 
FROM order_history oh 
WHERE 
	oh.symbol LIKE '%BTC%'
	AND oh.status = 'FILLED'
order by oh.update_time ASC ;
```

## Test results of DCA calculator

![](test/results/BTC-profits-over-time-corrected.png)