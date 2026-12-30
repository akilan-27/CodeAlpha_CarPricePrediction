# Used-car price prediction

**CodeAlpha · Data Science · Task 3**

How well can a model estimate a used car's selling price from its listing details? On 40 held-out cars, a random forest reduced mean absolute error from **₹3.06 lakh to ₹1.08 lakh** compared with always quoting the training median.

![Predicted and observed sale prices with the largest errors](results/prices.svg)

| Model | MAE (₹ lakh) | RMSE (₹ lakh) | R² |
| --- | ---: | ---: | ---: |
| Training median | 3.060 | 5.913 | −0.036 |
| Random forest | 1.078 | 2.674 | 0.788 |

The median absolute error was ₹0.40 lakh. One 2010 Land Cruiser sold for ₹35 lakh, while the model predicted ₹19.36 lakh. That one miss helps explain the large gap between the mean and median errors. Treat rare and expensive vehicles with caution.

## From listings to predictions

1. The 301-row file includes two-wheelers. The passenger-car model list in `analysis.py` excludes 100 rows and maps the retained models to four makes. Removing two exact duplicates leaves 198 distinct listings.
2. Use 2018, the latest model year, as a fixed age reference. Estimate distance per year with a one-year minimum denominator. Include the listed present price, kilometres driven, prior owners, model, make, fuel, transmission and seller type. The file provides no horsepower or fuel-economy fields.
3. Reserve 40 rows for testing. Fit one-hot encoders inside each training fold. Compare the random forest and Extra Trees on five folds of the remaining 158 rows. Their cross-validation MAEs were 0.942 and 0.960 lakh respectively.
4. Refit the winner on all 158 training rows. Evaluate it and a median baseline on exactly the same held-out cars. [Fold results](results/cross_validation.csv) · [Test metrics](results/metrics.csv) · [Individual errors](results/predictions.csv)

These figures describe a historical sample with a random split. The same model name can appear on both sides. Live pricing would require recent local sales, vehicle condition, and validation on later dates. A listing's present price must be known at prediction time.

## Example estimate

After setup, run the command below for a 2015 Swift with a reference price of ₹6.5 lakh and 35,000 km on the odometer.

```sh
python analysis.py --estimate swift 2015 6.5 35000 Petrol Dealer Manual --owners 0
```

Expected historical estimate **₹4.79 lakh**. Quote multiword model names, for example `"wagon r"`. Use `python analysis.py --help` for argument order.

## Reproduce the analysis

Use Python 3.12. From a terminal, clone the repository and create an environment.

```sh
git clone https://github.com/akilan-27/CodeAlpha_CarPricePrediction.git
cd CodeAlpha_CarPricePrediction
python -m venv .venv
```

Activate with `.venv\Scripts\activate.bat` in Windows Command Prompt or `source .venv/bin/activate` on macOS or Linux. Then run

```sh
python -m pip install -r requirements.txt
python analysis.py
python -m unittest -v
```

The first run downloads a [fixed public CSV snapshot](https://github.com/minakdr/Car-price-prediction-using-Stacking-ensemble-modeling-technique/blob/1b3114f9779df7c748b232bb0a2fc428a661df25/car%20data.csv) from GitHub. The [Kaggle listing in the internship brief](https://www.kaggle.com/datasets/vijayaadithyanvg/car-price-predictionused-cars) is provided for reference. Analysis used the linked mirror. The raw CSV stays local. If downloads are blocked, save the raw snapshot beside `analysis.py` as `input.csv`. The loader verifies the SHA-256 checksum, ignoring line-ending differences. No account or API key is needed.

See [the demo guide](DEMO.md) for a short walkthrough.
