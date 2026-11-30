# Project instructions

## Scope and layout

- Follow the [course project brief](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/). Part (a) is time series using UCI Bike Sharing (`day.csv`). Part (b) is text using the official IMDb train and test splits.
- Keep one Jupyter Book under `book/`. Use `03_temporal_preprocessing.ipynb` and `06_text_preprocessing.ipynb` for the selected parts. Keep the book overview in `index.md` and the comparative discussion in `report.md`.
- Keep the README current with student details, dataset descriptions and sources, build instructions, and the verified GitHub Pages URL. Pin the Python dependencies used by the book in `requirements.txt`.
- Keep dataset download and preparation executable from the notebooks. Cache raw inputs under `data/raw/` and write derived files to `data/processed/`. Keep downloaded data, generated data, virtual environments, and book build output out of source commits.

## Branches and commits

- Before starting work, run `git fetch origin` and `git pull --ff-only` on the current tracked branch. Base the new branch on the latest relevant upstream commit.
- Use `feat/<short-name>` for new work, `fix/<short-name>` for fixes, and `report/<short-name>` for report work. Use lowercase, hyphenated names.
- Commit each coherent, working change as you go. Keep messages short and specific, for example `feat: add bike-sharing loader`, `fix: keep the chronological split intact`, or `report: compare interpolation errors`.

## Notebooks and verification

- Introduce each technique in Markdown with its rationale and any applicable formula. Follow with runnable Python and a short interpretation. Store numerical results in Python variables and print or display them.
- Keep the bike evaluation chronological and build features from information available at the forecast cutoff. Fit text vocabularies, transformations, and models on the training split or the current training fold. Reuse fixed data splits, seeds, and evaluation inputs for comparable experiments.
- Run `jupyter-book build book --all --warningiserror` from the repository root before publishing. Verify the published book and chapter links. Submission consists of the single public book URL on Moodle.
