# Comparative discussion

## Bike rentals

- **Gap filling.** Linear interpolation had the lowest MAE (663.67 rentals) and RMSE (944.99 rentals) on one shared mask of 29 out of 584 training days. Use it for retrospective repair when observations are available on both sides of a gap. Forward fill remains an option for a real-time gap with only past values.
- **Stationarity.** ADF and Phillips–Perron gave different decisions on the raw level, while KPSS rejected level stationarity. After first differencing, both unit-root tests rejected and KPSS was consistent with level stationarity. Use first differences for analyses that require stationarity and retain rental counts as the forecast target.
- **Weekly decomposition.** The additive fit had the smallest in-sample residual variance ratio (16.48%). The corresponding ratios were 16.63% for the multiplicative fit and 18.15% for robust STL. Keep the STL components for descriptive anomaly analysis. Evaluate forecast features separately using only information available at each prediction cutoff.

The reconstruction scores come from one randomly masked training sample and the variance ratios measure in-sample fit. Forecasts use the final 147 dates as a chronological holdout. Lagged rental observations from earlier holdout dates become available for subsequent one-day forecasts, matching rolling daily use.

- **Anomalies.** The Z-score, MAD residual, and Isolation Forest rules flagged 16, 88, and 28 training dates respectively. Their overlap table is reported in the notebook. These detectors support review of unusual observations and do not justify automatic deletion.
- **Forecasting.** On the 147-date chronological holdout, the lag-only Random Forest had MAE 896.36 and RMSE 1,290.09 rentals. The expanded history-only feature model had MAE 1,009.27 and RMSE 1,442.77. The last-week baseline had MAE 1,194.73 and RMSE 1,759.66. The lag-only model is preferred for this split, while the expanded feature set remains useful for analyzing calendar effects.
- **Granger screen.** The notebook screens differenced weather and rental series within the training period. It reports the direction, selected lag, and p-value for each pair. Selecting the minimum p-value over several lags and pairs makes this an exploratory screen. Interpret the graph as evidence about predictive relationships.

## IMDb reviews

The training and test splits each contain 12,500 negative and 12,500 positive reviews. The Mann–Whitney test for review word counts returned p = 0.6491. The first 10,000 vocabulary types had an estimated Zipf slope of -1.208.

- **Normalization.** The pipeline reduced the training vocabulary from 79,718 raw types to 79,629 after the final whitespace stage, while the mean tokenized review length fell from 236.41 to 232.30 words. HTML removal produced the largest early length change in this dataset.
- **Tokenization.** The four tokenizer tables report vocabulary size, sequence length, and test OOV rate. Sentence tokens are complete sentences, so repeated wording determines their coverage. Word and BPE tokens provide finer units for sentiment modeling. Character sequences preserve coverage while making sequences longer.
- **Stop words.** Removing the scikit-learn English stop-word list reduced the count-vector vocabulary from 46,952 to 46,642 and improved Multinomial Naive Bayes accuracy from 0.8134 to 0.8206. Macro F1 increased from 0.8126 to 0.8199. Mean token–label mutual information on the fixed 2,000-feature diagnostic subset was 0.0001 for both variants. The next chapter will compare stemming, lemmatization, and richer vector representations.
- **Stemming and lemmatization.** Porter, Snowball, and WordNet variants are compared with vocabulary collision rates and the same five-fold Logistic Regression pipeline. The notebook reports the measured trade-offs.
- **Feature spaces.** BoW, TF-IDF 1–3 grams, Word2Vec document means, and a fixed seeded sample are compared with dimensions, sparsity, cosine similarity, and silhouette score. t-SNE uses the same 600-review sample for each representation.
- **Semantic embeddings.** A pretrained all-MiniLM-L6-v2 Sentence Transformer is compared with TF-IDF using K-Means silhouette and three-fold Linear SVM macro F1 on 1,200 seeded reviews. The model cache and the exact sample policy are documented in the notebook.

The final review adds an unchanged-word baseline with five-fold macro F1 0.8879. Porter, Snowball, and WordNet score 0.8852, 0.8853, and 0.8866 respectively. Retaining word forms is the preferred choice under this pipeline, although the differences are small. Complete-sentence tokens have 264,092 training types and 97.26% test OOV, illustrating the cost of treating whole sentences as atomic units.

With TF-IDF fitted inside each cross-validation fold, the advanced Linear SVM comparison gives macro F1 0.8281 for TF-IDF and 0.7715 for Sentence Transformer. K-Means silhouette favors Sentence Transformer at 0.0334 versus 0.0030. Sentiment classification and geometric clustering therefore support different choices. The advanced sample contains 1,200 training reviews, and the pretrained encoder truncates long inputs to its configured token limit. The broader feature-space analysis is descriptive and uses a fixed random subset. These sample and model limits should accompany any interpretation of the results.

The 600-review t-SNE subset uses the first sorted indices from the larger random sample. Since IMDb is ordered by label, its displayed class proportions are uneven. The plots illustrate representation geometry within that subset. Class-separation conclusions should rely on the larger quantitative sample and cross-validation results.
