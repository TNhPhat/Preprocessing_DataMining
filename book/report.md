# Comparative discussion

## Bike rentals

Linear interpolation gives the lowest reconstruction errors on the shared mask of 29 out of 584 training days, with MAE 663.67 and RMSE 944.99 rentals. I would choose it for retrospective gaps when observations on both sides are available. Forward fill is useful when a gap must be filled using past values alone. These scores come from one random mask, so they provide a limited comparison of reconstruction performance.

The stationarity tests disagree on the raw level. ADF and Phillips-Perron reach different decisions about a unit root, and KPSS rejects level stationarity. After first differencing, both unit-root tests reject and KPSS is consistent with level stationarity. First differences are therefore the working choice for analyses that require stationarity. Keeping rental counts as the forecast target makes the prediction errors easier to interpret.

The additive weekly decomposition has the lowest residual variance ratio at 16.48%. Multiplicative decomposition gives 16.63%, and robust STL gives 18.15%. These ratios describe in-sample fit. I retain the STL components for descriptive anomaly analysis, while forecasting features use only the history available at each prediction cutoff.

The Z-score, MAD residual, and Isolation Forest rules flag 16, 88, and 28 training dates respectively. Their overlap identifies observations flagged by more than one method. Each flagged value needs contextual review before removal or replacement.

Forecasting uses the final 147 dates as a chronological holdout. Rental observations from earlier holdout dates become available for subsequent one-day forecasts, matching daily use. On these same dates, the lag-only Random Forest achieves MAE 896.36 and RMSE 1,290.09 rentals. The expanded model gives MAE 1,009.27 and RMSE 1,442.77, while the last-week baseline gives MAE 1,194.73 and RMSE 1,759.66. I would use the lag-only model for this split. The expanded model still provides a way to examine calendar effects, although its added features increase forecast error here.

The Granger screen uses differenced weather and rental series from the training period. Each ordered pair has a reported direction, selected lag, and p-value. Taking the minimum p-value over several lags and pairs makes the screen exploratory. The graph describes predictive relationships that would need further evidence for a causal interpretation.

## IMDb reviews

The official training and test splits each contain 12,500 negative and 12,500 positive reviews. The Mann-Whitney test for review word counts gives p = 0.6491. The estimated Zipf slope over the first 10,000 vocabulary types is -1.208.

Normalization reduces the training vocabulary from 79,718 raw types to 79,629 after the final whitespace stage. Mean tokenized review length falls from 236.41 to 232.30 words, with HTML removal producing the largest early change in length.

The tokenizer comparisons measure vocabulary size, sequence length, and test OOV. Complete sentences form 264,092 training types and have 97.26% test OOV, so their coverage depends heavily on repeated wording. Word and BPE tokens provide finer units for sentiment modeling. Character tokens preserve coverage at the cost of longer sequences.

Removing scikit-learn's English stop words reduces the count-vector vocabulary from 46,952 to 46,642. Multinomial Naive Bayes accuracy rises from 0.8134 to 0.8206, and macro F1 rises from 0.8126 to 0.8199. Mean token-label mutual information is 0.0001 for both variants on the fixed 2,000-feature diagnostic subset. Stop-word removal helps this classifier under the tested setup.

The unchanged-word baseline has five-fold macro F1 0.8879. Porter, Snowball, and WordNet score 0.8852, 0.8853, and 0.8866 respectively. Their vocabulary collision rates describe how much each transformation merges distinct words. I would retain the original word forms for this pipeline, although the score differences are small.

The feature-space analysis compares BoW, TF-IDF with 1 to 3 grams, and Word2Vec document means on a fixed random subset. Dimensions and sparsity describe the size of each representation. Within-class and between-class cosine similarity and silhouette score describe its geometry. The t-SNE plots use the same 600-review subset for all representations.

That t-SNE subset takes the first sorted indices from the larger random sample. IMDb is ordered by label, so the displayed class proportions are uneven. The plots describe the geometry of this subset. The larger quantitative sample and cross-validation results provide a stronger basis for judging class separation.

The advanced comparison uses the same 1,200 seeded training reviews for TF-IDF and the pretrained all-MiniLM-L6-v2 Sentence Transformer. Model caching and sample selection are documented with the experiment. With TF-IDF fitted inside each cross-validation fold, Linear SVM macro F1 is 0.8281 for TF-IDF and 0.7715 for Sentence Transformer. K-Means silhouette favors Sentence Transformer at 0.0334 versus 0.0030. I would choose TF-IDF for sentiment classification under this setup, while the embedding model gives the more separated K-Means clusters.

The pretrained encoder truncates long reviews to its configured token limit. Both that limit and the size of the advanced sample affect how broadly these results can be applied.
