# Comparative discussion

## Bike rentals

### Data and reconstruction

The UCI Bike Sharing daily file contains 731 observations from 2011–2012. The first 584 dates support method choices, and the last 147 form the chronological forecast holdout. Same-day casual and registered counts sum to the target and are excluded from predictors, together with realized target-day weather.

Linear interpolation leads on the original shared mask of 29 training dates (MAE 663.67; RMSE 944.99 rentals). Across 20 paired masks, its mean MAE is 547.50 and mean RMSE is 809.73, with an RMSE standard deviation of 184.78. This supports choosing it for retrospective interior gaps under the simulated mechanism. It requires observations on both sides. The experiment does not establish performance on prolonged outages or missingness associated with unusual demand. Following the course Q&A, Ljung–Box uses only the 29 interpolation residuals at masked dates, sorted chronologically. Its lags 7 and 14 count masked observations, whose calendar gaps vary. The nominal test therefore examines dependence in that ordered sequence; large p-values do not certify preservation of calendar-day dependence.

### Transformations and anomalies

ADF and Phillips–Perron disagree on the raw rental level, while KPSS rejects level stationarity. After first differencing, both unit-root tests reject and KPSS is consistent with level stationarity. First differences are the working representation for the Granger analysis; forecasting retains rental counts so its errors stay in rental units.

The additive weekly decomposition has the lowest residual variance ratio, 16.48%, compared with 16.63% for the multiplicative model and 18.15% for robust STL on the same 578 dates. These are descriptive fit measures. STL is retained for its local components, with separate history-only fits for forecasting.

On 555 common dates, Z-score on the deseasonalized series flags no dates, STL–MAD flags 86 (15.50%), and Isolation Forest flags 28 (5.05%). The latter two have Jaccard overlap 0.267. Removing seasonality leaves the trend in the Z-score input, which broadens its global reference scale. Removing trend as well changes what counts as a departure; the detectors therefore answer different diagnostic questions.

The context table links flags to observed weather and calendar variables. For example, 22 April 2012 has 1,027 rentals, residual −5,573 and 6,105 fewer rentals than a week earlier, alongside light precipitation and high humidity. Similar conditions accompany the low demand on 29 October 2011. Other large negative residuals occur on working days without extreme humidity. These observations motivate review without establishing causes or justifying automatic deletion.

### Forecast feature ablation

PACF on training dates selects p = 8 under the declared interval-based rule. Each model uses lags 1–8 and the same 494 training / 147 test rows after the 90-day history requirement. STL trend, seasonal, residual and deseasonalized features are computed from the 90 observations preceding each target date. A target-value perturbation check confirms that changing the target cannot change that day's predictors. Calendar inputs include cyclic encodings, holidays and a predeclared Halloween candidate. Only one Halloween occurs in the original training period, so its separate demand effect cannot be estimated reliably from this experiment.

| Model | MAE (rentals) | RMSE (rentals) | RMSE change vs lag-only |
| --- | ---: | ---: | ---: |
| Lag-only Random Forest | 860.46 | 1,245.85 | 0.00% |
| Lag + calendar | 873.55 | 1,222.30 | −1.89% |
| Lag + STL | 873.79 | 1,244.62 | −0.10% |
| Lag + rolling | 1,026.93 | 1,458.89 | +17.10% |
| All feature groups | 1,003.92 | 1,438.58 | +15.47% |
| Last-day baseline | 878.39 | 1,282.32 | +2.93% |
| Last-week baseline | 1,194.73 | 1,759.66 | +41.24% |

Calendar features give the lowest RMSE, while lag-only has the lowest MAE. STL alone has little effect, and rolling features increase error in this configuration. Adding every group does not improve this small sample. Correlated summaries and changing demand levels are plausible explanations, but this ablation does not isolate them. The results describe this holdout, which permits observed earlier test days to enter subsequent one-day forecasts; they do not measure a fixed-origin 147-day forecast. Additional chronological validation is needed for model selection, and small differences should not be treated as established improvements.

### Granger diagnostics

The first-differenced rental and weather variables meet the stated stationarity decision rule. BIC selects a stable four-variable VAR(2). Six directions pass Benjamini–Hochberg correction across the 12 conditional tests, including temperature → rentals (adjusted p = 0.01126). Residual whiteness is nevertheless rejected at p = 7.44 × 10⁻¹⁵. The graph therefore presents nominal exploratory associations under an incomplete lag specification. It does not establish confirmed predictive relationships or physical causation and does not change the forecasting inputs.

## IMDb reviews

### Data and normalization

IMDb provides 25,000 training and 25,000 test reviews, each balanced across negative and positive labels. The input audit finds no missing or empty texts, but finds 96 repeated texts within training and 199 within test. The experiments preserve the official partitions. These historical English movie reviews do not cover neutral sentiment or general-domain writing. The Mann–Whitney word-length test gives p = 0.6491, and the estimated Zipf slope over the first 10,000 vocabulary types is −1.208.

The normalization audit uses case-sensitive whitespace tokens throughout. Vocabulary falls from 280,617 raw types to 86,240 after cleaning, a 69.27% reduction. Lowercasing alone reduces the preceding vocabulary by 11.08% without changing lengths. Special-character replacement reduces vocabulary size by 62.74%, while slightly increasing whitespace-token counts by splitting some punctuation-joined strings. Mean length changes from 233.79 to 232.34 such tokens. Whitespace collapse leaves this vocabulary unchanged but reduces mean character length from 1,303.01 to 1,264.46. Stage-by-stage quantiles and boxplots show the effects on the whole length distribution. The downstream lowercase NLTK word tokenizer uses a different definition and yields 79,629 training types; that figure is not a competing estimate of the whitespace vocabulary.

### Tokenization and stopwords

Complete sentences form 264,092 training types and have 97.26% test OOV, compared with 0.99% for words and 0% for characters and BPE in this cleaned corpus. Average test sequences contain 10.65 sentences, 227.07 words, 260.51 BPE units or 1,234.35 characters. These rates describe coverage at different units. An unseen sentence can still consist entirely of familiar words.

| Stopword policy | Count vocabulary | Naive Bayes accuracy | Macro F1 | Mean MI over shared universe (nats) |
| --- | ---: | ---: | ---: | ---: |
| Keep | 46,952 | 0.8134 | 0.8126 | 0.00009235 |
| Remove | 46,642 | 0.8206 | 0.8199 | 0.00008738 |

MI uses binary document presence for every word in the complete reference training vocabulary. Removed columns become constant zero for the shared-universe average. The remaining active words average 0.00008796 nats. The 310 removed stopwords average 0.00075270 nats before removal, which exceeds the retained-word average. Negations such as “no” (MI 0.01143) and “not” (0.00228) are among the removed words. Stopword removal improves this Naive Bayes comparison while reducing measured word-label information. Its benefit therefore depends on the classifier and feature interactions; the result does not justify treating every removed word as irrelevant.

### Morphology and feature spaces

The unchanged-word baseline leads five-fold Logistic Regression macro F1 at 0.8879. Porter, Snowball and WordNet yield 0.8852, 0.8853 and 0.8866. Their collision rates are 0.4460, 0.5756 and 0.1894 respectively. WordNet here uses the default noun interpretation without POS tagging. I would retain the original forms for this pipeline. Differences are small, and these mean scores do not establish a reliable ranking without paired-fold uncertainty.

Representation comparisons use the same 6,000 training documents, the same 1,000 silhouette observations and the same 100 same-label / 100 different-label distinct-document pairs. TF-IDF ranges (1,1), (1,2) and (1,3) add bigrams and trigrams cumulatively. BoW has 24,436 columns and Word2Vec has 100; bigram/trigram TF-IDF matrices hit the 50,000-feature cap. Sparse count/TF-IDF matrices are approximately 99.4–99.5% zero, while Word2Vec document means are dense.

The word clouds use a custom matplotlib layout that measures text bounding boxes and places all top-50 words per class without overlap. Font sizes initially scale with square-root relative frequency, with smaller sizes allowed to fit long words. The ranked lists retain exact counts. Common function words and the raw HTML artifact “br” dominate both classes; the clouds motivate normalization rather than supplying a sentiment classifier.

Word2Vec is trained from scratch with a custom PyTorch Skip-gram negative-sampling implementation, using only official training reviews. It has 49,291 vocabulary entries, 100-dimensional center/context tables, a window of five tokens, five negatives per positive pair and three epochs. The trainer subsamples frequent tokens and samples one signed context offset per retained center, discarding out-of-review offsets. It processes about 2.45 million positive pairs and 24,998–24,999 contributing reviews per epoch. Mean negative-sampling loss falls from 2.8545 to 2.6639 and 2.6067. The loss describes the sampled context-prediction task; it is not a sentiment score. No comparison document lacks known word vectors.

For BoW and TF-IDF, mean between-label cosine slightly exceeds within-label cosine on the fixed pairs. Custom Word2Vec gives 0.9616 within-label and 0.9585 between-label cosine. The high, close values indicate substantial shared direction in averaged movie-review embeddings. Its label silhouette is 0.0386 versus 0.0043 for BoW; both remain near zero. The t-SNE plots use exactly 300 positive and 300 negative reviews with identical indices and explicit legends. They describe projected geometry rather than proving separable sentiment clusters.

### Frozen encoder comparison

The advanced comparison uses the same 1,200 seeded training reviews for both representations. With TF-IDF fitted inside each of three cross-validation folds, Linear SVM macro F1 reaches 0.8281, versus 0.7723 for the pretrained all-MiniLM-L6-v2 encoder. K-Means silhouette favors the encoder, 0.0340 versus 0.0030. I would use TF-IDF for this sentiment experiment, while recognizing that unsupervised cluster compactness rewards different structure from sentiment labels.

TF-IDF preserves corpus-specific lexical n-grams, so a supervised classifier can assign strong weights to explicit opinion phrases. Word2Vec shares information through local co-occurrence, but its static document mean loses order and context-specific word meanings. Sentence Transformer pools contextual states learned through external pretraining and can place different phrasings nearby. That semantic geometry can also reflect topic or style rather than sentiment polarity. A higher K-Means silhouette therefore need not produce better sentiment F1. The experiment observes this difference without identifying one mechanism as its cause.

The encoder uses external pretraining and truncates at 256 subword tokens. The advanced experiment also uses fewer reviews than the full morphology comparison, so their absolute classification scores are not controlled comparisons against each other. The conclusions remain specific to the declared samples, representations and models.
