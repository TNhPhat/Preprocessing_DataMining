# Data Mining Preprocessing Project Plan

**28 November–4 December 2026 · 30 hours · Ready by 3 December**

Submit one public GitHub Pages link on Moodle by the class cutoff on **Friday, 4 December**. That date is the planning target. Confirm the official cutoff in Moodle on the first day. The graded deliverable is a single Jupyter Book with runnable Python notebooks. [Official assignment and rubric](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/)

| Part | Dataset | Main question |
| --- | --- | --- |
| **(a) Time series** | UCI Bike Sharing, `day.csv`. Use `dteday` for the index and `cnt` as the target. It covers daily rentals in 2011–2012. [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | Does adding rolling, calendar, and decomposition features improve next-day rental forecasts over a lag-only model? |
| **(b) Text** | `stanfordnlp/imdb`. Use the official labeled train and test splits, 25,000 reviews each. [Hugging Face IMDb](https://huggingface.co/datasets/stanfordnlp/imdb) | How do cleaning, tokenization, and representation affect vocabulary coverage and sentiment classification? |

| Date | Hours | Checkpoint |
| --- | ---: | --- |
| Sat 28 Nov | 3 | Starter book online and both data loaders working |
| Sun 29 Nov | 5 | Time-series exploration and statistical comparisons |
| Mon 30 Nov | 5 | Time-series chapter complete |
| Tue 1 Dec | 5 | Text EDA, normalization, tokenization, and stop-word results |
| Wed 2 Dec | 6 | Text chapter complete |
| Thu 3 Dec | 4 | Clean build and published book verified |
| Fri 4 Dec | 2 | Moodle submission confirmed |
| **Total** | **30** | |

For each experiment, write the method and formula where applicable, run the code, then add two or three sentences explaining the result and its limitations. Keep numerical results in Python variables and print or display them. Use a fixed seed for masks, samples, and stochastic methods.

## Saturday, 28 November · 3 hours

**Goal** — Make both datasets load in a book that already builds and deploys.

1. **15 min** — Confirm the Moodle cutoff and start the personal GitHub repository. Create a README with your name, student ID, dataset links, and placeholders for installation, build instructions, and the published link.
2. **65 min** — Set up Jupyter Book, a Python environment, and a dependency file. Add an index and two short notebook chapters. Run a local build and set up the first GitHub Pages deployment.
3. **55 min** — Implement the loaders in the notebook sources or in helpers imported by them. Download the UCI ZIP and read `day.csv`. Check that the parsed dates are sorted, unique, and continuous across both years. Load the official IMDb train and test splits and print row counts and label counts. Cache downloads locally.
4. **30 min** — Plot raw bike rentals and record the split policy. Use the first 80% of chronological bike targets for fitting and the final 20% for testing. Use IMDb training reviews for EDA and method selection and keep the official test split for test reporting.
5. **15 min** — Commit the setup and confirm that the starter book opens at the public URL. Record the build command you actually ran in the README.

**Checklist**

- [ ] Moodle cutoff recorded.
- [x] Both datasets load from notebook code.
- [x] Raw bike plot, split policy, and label counts are visible.
- [x] Starter book opens on GitHub Pages.

## Sunday, 29 November · 5 hours

**Goal** — Finish the time-series EDA and the gap-filling, stationarity, and decomposition comparisons.

1. **45 min** — Annotate the raw series for trend, seasonality, and noise. Plot ACF and PACF with a documented maximum lag and plot 7-, 30-, and 90-day rolling means and standard deviations. Record which lags and seasonal period the plots support.
2. **65 min** — Mask 5% of observed days using one fixed random mask. Compare forward fill, linear interpolation, quadratic and cubic polynomial interpolation, and cubic spline. Compute MAE and RMSE only at masked positions. For Ljung–Box, retain the daily index and document that unchanged days have zero reconstruction error and that this affects interpretation.
3. **65 min** — Run ADF, KPSS, and Phillips–Perron on the original series. Record p-values and each test's conclusion. If the series is nonstationary, evaluate first and second differencing, log, and Box–Cox where their input conditions hold. Rerun the tests after each transformation evaluated and discuss any disagreement.
4. **75 min** — Compare additive, multiplicative, and STL decomposition at a justified period. Start with seven days if the EDA supports a weekly cycle. Report residual variance ratios in comparable units and keep the detrended and deseasonalized outputs for anomaly analysis.
5. **50 min** — Add a short interpretation to each table. Check that the code keeps an untouched series for the next-day forecast. Run the notebook top to bottom.

**Checklist**

- [x] Raw plots, ACF/PACF, and all three rolling windows are present.
- [x] All gap-fill variants share one mask and have error scores and Ljung–Box results.
- [x] Stationarity table includes all three tests and explains disagreements.
- [x] Decomposition plots and residual variance comparison are visible.

## Monday, 30 November · 5 hours

**Goal** — Complete Part (a) with a reproducible next-day forecast and anomaly comparison.

1. **50 min** — Compare Z-scores on the deseasonalized series, Isolation Forest on rolling-window features, and STL residual thresholds. Mark detected dates on the time plot and describe overlaps and plausible explanations.
2. **85 min** — Build the forecast matrix. Use PACF to choose lags, compute trailing mean, standard deviation, min, max, and skewness at several window sizes, and add cyclical weekday and month features, holidays, and relevant events. Align the target to the next day. Compute decomposition features from history available at each forecast cutoff. Exclude `casual` and `registered` from the target date because together they sum to `cnt`.
3. **60 min** — Fit lag-only and expanded-feature Random Forest regressors on the same training period. Report MAE and RMSE on the same chronological holdout. Add the last week's same-day count as a simple baseline if it fits within this block.
4. **50 min** — Run Granger tests on suitable stationary series, starting with rentals and weather variables. Record test directions and lags, show a p-value matrix and directed graph, and interpret the results as predictive relationships.
5. **55 min** — Finish the results discussion, rerun Part (a), and verify that charts and key metrics appear in the book.

**Checklist**

- [x] Three anomaly methods appear on a time plot.
- [x] Feature rows use only data available at the forecast cutoff.
- [x] MAE and RMSE compare models on the same holdout.
- [x] The Granger p-value matrix, directed graph, and interpretation are present.
- [x] Part (a) runs end to end.

## Tuesday, 1 December · 5 hours

**Goal** — Finish the IMDb exploration and produce the cleaning, tokenization, and stop-word comparisons.

1. **65 min** — On the official training split, plot word and character counts by label and run Mann–Whitney U. Add a top-50 word table and word cloud per class, type-token ratios, and a log-log rank-frequency plot for Zipf.
2. **65 min** — Build a cleaning pipeline for case, HTML, URLs, mentions, hashtags, selected punctuation and digits, and whitespace. Decide how to handle contractions and negation. Add before-and-after examples and measure vocabulary and document length after each operation.
3. **80 min** — Compare word, sentence, character, and BPE tokenization. Build vocabularies on training data, train BPE on that split, and measure vocabulary size, average token sequence length, and test out-of-vocabulary rate. Define what counts as an out-of-vocabulary token for each method.
4. **60 min** — Compare keeping and removing stop words on the same split with Naive Bayes. Report vocabulary size, mean token–label mutual information, and classifier performance before and after. Note whether the chosen stop-word list removes sentiment cues such as negation.
5. **30 min** — Add interpretations, rerun the text chapter through the stop-word section, and check that the NLTK resources and tokenizer dependencies can be obtained reproducibly.

**Checklist**

- [x] Text EDA includes the length test, per-class word summaries, vocabulary diversity, and Zipf plot.
- [x] Each cleaning step has measured vocabulary and length effects.
- [x] All four tokenizers have reported coverage and length metrics.
- [x] Stop-word comparison includes Naive Bayes results.

## Wednesday, 2 December · 6 hours

**Goal** — Complete Part (b) with the stemming, lemmatization, and representation comparisons.

1. **75 min** — Compare Porter, Snowball, and WordNet against a shared unstemmed baseline. Define collision rate as the proportion of input vocabulary types that map to a form shared by another type. Report collision rates and use the same stratified five-fold Logistic Regression setup for each variant, with vectorizer fitting inside each fold.
2. **90 min** — Fit BoW, TF-IDF with up to 1, 2, and 3 grams, and Word2Vec using training reviews. Average the known word vectors for each review and document how you handle reviews without known words. Report feature count and sparsity for each representation.
3. **70 min** — Compare cosine similarity for same-label and different-label pairs and compute silhouette scores on a common seeded sample. Plot t-SNE on a fixed stratified sample of about 1,000 reviews. Keep the sample and settings consistent across plots and record any dimensionality reduction applied before t-SNE.
4. **65 min** — Compare a pretrained Sentence Transformer with TF-IDF. Use the same examples for both representations in the K-Means silhouette and Linear SVM comparisons. If you use a smaller seeded subset for this comparison, record its size and label counts for each split.
5. **60 min** — Consolidate results into comparison tables, explain which variants performed best under which metric, and run the text chapter end to end. Check runtime before the final clean build.

**Checklist**

- [x] Porter, Snowball, and WordNet have collision rates and five-fold CV results.
- [x] BoW, the three TF-IDF settings, and Word2Vec have dimensionality and sparsity results.
- [x] Same-label and different-label similarity, silhouette, and t-SNE are reported.
- [x] Sentence Transformer and TF-IDF have comparable K-Means and Linear SVM results.
- [x] Part (b) runs end to end.

## Thursday, 3 December · 4 hours

**Goal** — Have the complete book running and published by the end of the day.

1. **55 min** — Write the comparative discussion. For each part, state the preferred preprocessing choices, cite the numbers behind them, and explain one trade-off and one limitation. Code and book quality account for **40%**, including **20%** for comparative analysis and discussion. [Official assignment and rubric](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/)
2. **35 min** — Audit the notebooks against the rubric. Confirm that each technique has an explanation, runnable code, a result, and an interpretation. Check that scores and p-values are stored in Python variables and shown in the notebook.
3. **80 min** — Verify the README includes your name, student ID, dataset descriptions, pinned dependencies, setup and build instructions, and external links. Create a fresh environment and execute all chapters in build order. Fix missing downloads, paths, libraries, or kernel errors.
4. **55 min** — Rebuild and deploy the verified version. Open the public book in a private window. Click through every chapter and verify that graphs, tables, and narrative render.
5. **15 min** — Record the exact public submission URL and note any issue that still needs attention on Friday.

**Checklist**

- [ ] Comparative discussion explains choices using the measured results.
- [ ] README gives enough information to rebuild the book.
- [ ] Each notebook completes in a fresh environment.
- [ ] Every chapter renders at the public GitHub Pages URL.

## Friday, 4 December · 2 hours

**Goal** — Submit the public book URL and verify that Moodle recorded it.

1. **15 min** — Recheck the Moodle cutoff and open the public book in a private window. Confirm that both analyses and the discussion are visible.
2. **Up to 75 min** — Use this time only for submission-blocking fixes. Rebuild and verify pages affected by any fix. If the book passes the first check, submit immediately.
3. **15 min** — Paste the one published GitHub Pages URL into Moodle. Confirm that the saved submission is visible and the URL matches the public book.
4. **15 min** — Prepare for the oral exam. Practice explaining one preprocessing choice and one limitation from each part.

**Checklist**

- [ ] Public link opens and shows the completed book.
- [ ] Moodle shows the correct URL as submitted.
- [ ] One decision and one limitation from each chapter are ready to explain.

## If a work block runs long

Use small fixtures to debug and one seeded sample for expensive visualizations. Reuse the same splits, masks, and model settings across comparisons. Skip broad hyperparameter searches and extra charts. Finish the main comparison tables before extending Granger or Sentence Transformer experiments. The brief marks both as advanced and includes both in the grading table, so they have scheduled time. Keep the **3 December build block** available. [Official assignment and rubric](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/)
