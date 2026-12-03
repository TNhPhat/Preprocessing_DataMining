# Comparative discussion

## Bike rentals

- **Gap filling.** Linear interpolation had the lowest MAE (663.67 rentals) and RMSE (944.99 rentals) on one shared mask of 29 out of 584 training days. Use it for retrospective repair when observations are available on both sides of a gap. Forward fill remains an option for a real-time gap with only past values.
- **Stationarity.** ADF and Phillips–Perron gave different decisions on the raw level, while KPSS rejected level stationarity. After first differencing, both unit-root tests rejected and KPSS was consistent with level stationarity. Use first differences for analyses that require stationarity and retain rental counts as the forecast target.
- **Weekly decomposition.** The additive fit had the smallest in-sample residual variance ratio (16.48%). The corresponding ratios were 16.63% for the multiplicative fit and 18.15% for robust STL. Keep the STL components for descriptive anomaly analysis. Evaluate forecast features separately using only information available at each prediction cutoff.

The reconstruction scores come from one randomly masked training sample and the variance ratios measure in-sample fit. Next-day forecast quality will be assessed on the separate chronological holdout using MAE and RMSE.

- **Anomalies.** The Z-score, MAD residual, and Isolation Forest rules flagged 16, 88, and 28 training dates respectively. Their overlap table is reported in the notebook. These detectors support review of unusual observations and do not justify automatic deletion.
- **Forecasting.** On the 147-date chronological holdout, the lag-only Random Forest had MAE 896.36 and RMSE 1,290.09 rentals. The expanded history-only feature model had MAE 1,009.27 and RMSE 1,442.77. The last-week baseline had MAE 1,194.73 and RMSE 1,759.66. The lag-only model is preferred for this split, while the expanded feature set remains useful for analyzing calendar effects.
- **Granger screen.** Differenced weather and rental series produced exploratory screened directions including windspeed to rentals (p = 0.0021), temperature to rentals (p = 0.0099), and rentals to temperature (p = 0.0296) at one-day lag. These are predictive associations across multiple tests and are not physical causality claims.

## IMDb reviews

The training and test splits each contain 12,500 negative and 12,500 positive reviews. The Mann–Whitney test for review word counts returned p = 0.6491. The first 10,000 vocabulary types had an estimated Zipf slope of -1.208.

- **Normalization.** The pipeline reduced the training vocabulary from 79,718 raw types to 79,629 after the final whitespace stage, while the mean tokenized review length fell from 236.41 to 232.30 words. HTML removal produced the largest early length change in this dataset.
- **Tokenization.** Word and sentence-word tokenization each had vocabulary size 79,629 and test OOV rate 0.99%. Character tokenization had 38 symbols and zero OOV under the observed character set. The 10,000-target BPE tokenizer learned 9,942 observed tokens, averaged 260.51 test tokens per review, and had zero OOV under its explicit unknown-token rule.
- **Stop words.** Removing the scikit-learn English stop-word list reduced the count-vector vocabulary from 46,952 to 46,642 and improved Multinomial Naive Bayes accuracy from 0.8134 to 0.8206. Macro F1 increased from 0.8126 to 0.8199. Mean token–label mutual information on the fixed 2,000-feature diagnostic subset was 0.0001 for both variants. The next chapter will compare stemming, lemmatization, and richer vector representations.
- **Stemming and lemmatization.** Porter, Snowball, and WordNet variants are compared with vocabulary collision rates and the same five-fold Logistic Regression pipeline. The notebook reports the measured trade-offs.
- **Feature spaces.** BoW, TF-IDF 1–3 grams, Word2Vec document means, and a fixed seeded sample are compared with dimensions, sparsity, cosine similarity, and silhouette score. t-SNE uses the same 600-review sample for each representation.
- **Semantic embeddings.** A pretrained all-MiniLM-L6-v2 Sentence Transformer is compared with TF-IDF using K-Means silhouette and three-fold Linear SVM macro F1 on 1,200 seeded reviews. The model cache and the exact sample policy are documented in the notebook.
- **Measured Day 5 results.** WordNet had the lowest collision rate (0.1894) and the highest five-fold macro F1 (0.8866), compared with Porter at 0.4460 and 0.8852 and Snowball at 0.5756 and 0.8853. Word2Vec produced the highest silhouette among the sampled feature spaces (0.0158). The Sentence Transformer had a higher K-Means silhouette than TF-IDF (0.0334 versus 0.0030), while TF-IDF had the stronger three-fold Linear SVM macro F1 (0.8323 versus 0.7715).
