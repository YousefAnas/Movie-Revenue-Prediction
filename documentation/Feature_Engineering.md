# Member 2 — Feature Engineering and Preprocessing

Notebook sections: 7–9.

## Feature preparation
The `production()` function creates 26 numerical features from cleaned movie records. These include budget, runtime, release year, company count, log budget, missing-budget and missing-runtime flags, sine and cosine month encoding, peak-month indicator, English-language and US-production indicators, 12 genre indicators and two genre interactions.

Genres use multi-hot encoding because a film can belong to several genres. Month encoding preserves the relationship between December and January. The selected peak months are May, June, July, November and December.

## Preprocessing
`forecast_inputs()` converts the features to float32. The `inputs_for()` pipeline uses median imputation and optional standardization. Preprocessing is fitted within training folds, rather than on validation data. Revenue is kept separate as the target; post-release audience ratings and popularity are excluded from the input features.

## Validation
Three TimeSeriesSplit folds preserve observation order after sorting by release year. Their training sizes are 1,357, 2,711 and 4,065, with 1,354 validation observations each. The shared prediction helper clips negative revenue estimates to zero. Feature selection is manual, not an automatic selection algorithm.
