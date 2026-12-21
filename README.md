# Predicting Hotel Booking Cancellations

A leakage-free machine learning pipeline that estimates, at booking time, how likely a hotel booking is to be cancelled. It compares a transparent Logistic Regression baseline with a tuned HistGradient Boosting model.

I built this project for the Intro to AI and Machine Learning module of my MSc in Data Science, AI & Digital Business at GISMA University of Applied Sciences, Germany (module mark 100/100).

## The problem

When a guest cancels close to arrival, the hotel often cannot resell the room, and frequent cancellations make staffing, supplies and overbooking hard to plan. With a cancellation risk for each booking, the hotel can ask risky bookings for a deposit, set overbooking more sensibly, or send reminders to guests likely to drop out.

## Data

- Dataset: Hotel Booking Demand (Antonio, de Almeida and Nunes, 2019), *Data in Brief*, 22, pp. 41-49, https://doi.org/10.1016/j.dib.2018.11.126
- Size: 119,390 bookings from a city hotel and a resort hotel in Portugal (arrivals July 2015 to August 2017), 31 inputs and 1 target (`is_canceled`)
- `hotel_bookings.csv` is included in this repo, so the notebook runs as it is.

## What I did

1. EDA: missing values, duplicates, target balance (about 27% cancelled after cleaning), lead time, deposit type, market segment and correlations with the target.
2. Leakage check: removed `reservation_status` and `reservation_status_date`, because they record what happened after booking and would let the model cheat.
3. Cleaning: dropped 32,252 duplicate rows (so the same booking cannot land in both train and test) and 168 impossible rows (zero guests, negative or extreme prices), leaving 86,970 bookings.
4. Features: turned missing `agent` into a `has_agent` flag, dropped the 94%-empty `company`, built two combined features, and reduced `country` from 177 values to the top 10 plus "Other".
5. Preprocessing comparison: compared one-hot encoding with and without scaling in cross-validation. Scaling helped Logistic Regression (CV ROC-AUC 0.830 to 0.844), so each model got the preprocessing that suits it.
6. Tuning: grid search for Logistic Regression and randomised search for HistGradient Boosting, both with cross-validation on ROC-AUC, on a stratified sample of 40,000 bookings (70% train, 30% test).
7. Evaluation: test-set classification reports, confusion matrices, ROC curves, train-versus-test check, a real loss curve with early stopping, a learning curve, permutation importance and Logistic Regression coefficients.

## Results (test set, 12,000 bookings)

| Model | Accuracy | ROC-AUC | Cancelled precision | Cancelled recall |
|---|---|---|---|---|
| Logistic Regression (tuned) | 0.80 | 0.842 | 0.68 | 0.49 |
| HistGradient Boosting (tuned) | 0.84 | 0.901 | 0.74 | 0.64 |

HistGradient Boosting wins clearly, which shows the problem has non-linear interactions that a linear model misses. Train and test scores are close for both models, so neither is overfitting.

Main drivers of cancellation: lead time, deposit type, market segment and country, number of special requests, and previous cancellations.

## Recommendations for the hotel

- Ask for deposits or stricter terms on long-lead-time bookings from high-cancellation channels.
- Set overbooking from each booking's predicted probability, not a flat historical rate.
- Send confirmation reminders or small incentives to bookings flagged as high risk.
- Choose the decision threshold from the real cost of an empty room versus the cost of acting on a booking that would have stayed.

## Limitations

- Data from two Portuguese hotels in 2015 to 2017, so the model would need retraining for other hotels or years.
- The "Non-Refund deposit" pattern is a known quirk of this dataset and may overstate that feature's importance.
- Models were tuned on a 40,000-booking sample for speed. Setting `MODEL_SAMPLE = None` uses all cleaned data.

## How to run

```bash
git clone https://github.com/anandborkaraero20-cpu/hotel-cancellation-prediction.git
cd hotel-cancellation-prediction
pip install -r requirements.txt
jupyter notebook hotel_cancellation_prediction.ipynb
```

## Files

- `hotel_cancellation_prediction.ipynb`: the full notebook with outputs
- `hotel_bookings.csv`: the dataset
- `requirements.txt`: Python packages

## Reference

Antonio, N., de Almeida, A. and Nunes, L. (2019) 'Hotel booking demand datasets', *Data in Brief*, 22, pp. 41-49. https://doi.org/10.1016/j.dib.2018.11.126

## Author

Anand Surendra Borkar, [GitHub](https://github.com/anandborkaraero20-cpu), [LinkedIn](https://www.linkedin.com/in/anand-surendra-borkar-19567472)
