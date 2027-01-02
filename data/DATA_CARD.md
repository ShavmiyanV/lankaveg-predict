# LankaVeg Predict - Dataset Card

## Description

This dataset contains historical weekly vegetable
retail prices from selected markets in Sri Lanka.
It supports one-week-ahead retail price prediction.

## Original Source

Team Synapse, University of Moratuwa, Sri Lanka.

Original dataset:
https://huggingface.co/datasets/teamSynapse/sri-lanka-weekly-vegetable-retail-farmer-price-dataset

Original research:
https://arxiv.org/abs/2606.29248

Credit: Ranuga Weerasekara, Heshan Nethmina,
Manuja Ranathunga, Vinma Wettasinghe and
Dinithi Navodya.

## Underlying Data Sources

- HARTI
- Open-Meteo
- Ceypetco
- Central Bank of Sri Lanka

## License

CC BY 4.0
https://creativecommons.org/licenses/by/4.0/

This project provides a modified version of the
original dataset with attribution to its creators.

## Dataset Statistics

- Original records: 61,152
- Cleaned records: 61,152
- Model-ready records: 59,976
- Period: 2013-2019
- Retail markets: 14
- Vegetable varieties: 12
- Duplicate records: 0

## Files

- processed/cleaned_vegetable_prices.csv
- processed/model_dataset.csv

## Model Dataset Features

| Column | Description |
|---|---|
| year | Target observation year |
| retail_market | Retail market location |
| vegetable_type | Vegetable category |
| week_number | Target week number |
| retail_price_lag_1 | Previous week's retail price |
| rain_sum_lag_1 | Previous week's recorded rainfall |
| mean_apparent_temperature_lag_1 | Previous week's recorded apparent temperature |
| lanka_auto_diesel_price_lag_1 | Previous week's diesel price |
| usd_exchange_rate_lag_1 | Previous week's exchange rate |
| retail_price | Target retail price in LKR |
| split | Training, validation or testing category |

## Preprocessing and Feature Engineering

- Removed an entirely empty column.
- Checked and removed duplicate records if present.
- Standardized text whitespace.
- Converted week labels into numerical values.
- Validated weekly coverage.
- Created previous-week features within each
  year, market and vegetable group.
- Excluded the first week of each group from
  the model-ready dataset.
- Used chronological dataset splitting.

## Dataset Splits

- Training: 2013-2017
- Validation: 2018
- Testing: 2019

## Limitations

- The data covers historical observations only.
- Only selected markets and vegetables are included.
- There are 2,357 missing farmer-price values in
  the cleaned dataset.
- Farmer price is not used in the initial model.
- The dataset does not include 2024 observations.
- Predictions may not generalize to recent market
  conditions without updated data and retraining.
- Precise price quantity units require confirmation
  from the original source.