# Unemployment Analysis

This repo contains a Python analysis of unemployment rate data for India.

## Contents

- `unemployment_analysis.py`: loads the CSV, cleans the data, computes trends, and saves charts.
- `Unemployment in India.csv`: source dataset.
- `requirements.txt`: Python package dependencies.
- `outputs/`: generated image files.

## How to run

1. Install dependencies:
   `pip install -r requirements.txt`
2. Run the analysis script:
   `python unemployment_analysis.py`

## Outputs

- `outputs/unemployment_trend_national.png`
- `outputs/unemployment_trend_by_area.png`
- `outputs/covid_impact.png`
- `outputs/seasonal_pattern_by_month.png`
- `outputs/top_regions_unemployment.png`

## Insights

- The national unemployment trend shows a clear rise during the Covid period.
- Urban and rural unemployment trends diverge, with urban values generally higher in the dataset.
- Covid-era average unemployment is noticeably elevated compared to pre-Covid months.
- Monthly seasonality is visible, with peaks around March to June.
- The top regions by average unemployment rate point to areas that may need targeted support.
