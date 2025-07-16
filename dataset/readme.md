## Dataset naming convention

we will maintain 2 directories for each `raw-data` and processed data `processed-data` 
- `raw-data` - will contain the original file that contain raw data from the source
- `processed-data` - will contain csv files that cleaned and prepared for the learnng algorithm

### Directory structure


```
dataset
|___ calculated-data
|    |__ BTC-daily-calculated.csv
|___ processed-data
|    |__ BTC-daily-processed.csv
|__ raw-data
|    |__ BTC-daily.csv
|__ data_processor.py
```

### Processed data csv file header
Following csv headers are the proposed csv headers

```csv
date,symbol,open,high,low,close
```
- `date`    - starting date of the candlestick (yyyy-MM-dd)
- `open`    - open price
- `high`    - highst price
- `low`     - lowest price
- `close`   - closed price

### Data proceessor (`data_processor.py`)
This python script will read and generate csv files according to the proposed csv format

### Data Calculator (`data_calculator.py`)
This python script will read data files and calculate MACD, EMA, RSI