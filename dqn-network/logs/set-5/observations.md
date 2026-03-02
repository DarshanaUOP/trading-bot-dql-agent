# OBSERVATIONS AND CHANGES FOR TEST ROUND 5

## Chhanges

- The major change to is to change `MACD` to `Z-Score MACD` as state parameter.

## Observations

We observed that the saved model has no data inside other than NaN while using the online tool https://myhdf5.hdfgroup.org/ 

![](model-vsualyse.png)


Here are Some matrices our python scripts generated

- Sell and Buy with `DCA - Price` 
    ![](dca-price.png)

- Profits collected when trining 
    ![](profits-with-training-episodes.png)

    ![](profits-with-training-episodes-neg.png)

- Desicions made and profits collected for training episode 8
    ![](decisions-made-for-episode-8.png)

- Profits Distribution
    ![](Trade-profit-distribution.png)

## Issues to be fixed

- h5 file do not save model properly
    - https://github.com/DarshanaUOP/binance-bot-dql-agent/issues/27 

## Checking for issues with data calculation

create shorten version of csv file using 

```cat 2026-02-20-00-44-48_data-log.csv | grep -A 1 -B 1 -E "BUY|SELL" --no-group-separator > 2026-02-20-00-44-48_data-log-filtered.csv```

