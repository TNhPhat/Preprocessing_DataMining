# Data Mining Preprocessing

This book compares preprocessing techniques on daily bike rentals and movie reviews. Each chapter ties the preprocessing choices to a measurable outcome.

Trương Nhật Phát · Student ID 24127008

The time-series chapter uses 731 daily observations from UCI Bike Sharing (2011–2012), with total rentals as the next-day target. The text chapter uses the official 25,000 training and 25,000 test reviews from Stanford IMDb, labeled negative or positive. Each chapter introduces its data fields, sources and limitations before analysis.

- **Bike rentals** use a chronological holdout to compare features for next-day forecasts.
- **Movie reviews** use the official IMDb split to examine vocabulary coverage and sentiment classification.

The comparative discussion connects interpolation, anomaly detection, feature construction and text transformations to their measured results. Raw inputs are cached under `data/raw/`; executable notebooks write derived tables under `data/processed/`.
