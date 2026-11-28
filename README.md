# Data Mining Preprocessing

- **Student:** Trương Nhật Phát
- **Student ID (MSSV):** 24127008

This individual project uses Python notebooks to compare preprocessing techniques on two types of data. The notebooks and comparative report form one Jupyter Book.

[Open the Jupyter Book on GitHub Pages](https://tnhphat.github.io/Preprocessing_DataMining/)

| Part | Dataset | Scope |
| --- | --- | --- |
| (a) Time series | [UCI Bike Sharing](https://archive.ics.uci.edu/dataset/275/bike+sharing+dataset) | Daily Capital Bikeshare rentals in 2011–2012. Use `day.csv` to study seasonality, gaps, and features for next-day forecasts. |
| (b) Text | [IMDb Movie Reviews](https://huggingface.co/datasets/stanfordnlp/imdb) | English reviews for binary sentiment. Use the official labeled splits to compare cleaning, tokenization, and text representations. |

## Build locally

Use Python 3.12. From the repository root, create and activate a virtual environment.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

On macOS or Linux, activate it with `source .venv/bin/activate`. Run the following commands in the activated environment.

```sh
python -m pip install -r requirements.txt
jupyter-book build book --all --warningiserror
```

Open `book/_build/html/index.html`. The build executes the notebooks. The first build needs internet access to download the datasets, which the notebooks cache under `data/raw/`. Save generated data under `data/processed/` if needed. Both directories are excluded from version control except for their placeholders.

## Publish

Select **GitHub Actions** as the Pages source in the repository settings. The publishing workflow executes the notebooks on pull requests to `main` and publishes the HTML on pushes to `main` or the initial `feat/book-setup` branch.

## Resources

- [Course project brief](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/)
- [Jupyter Book build guide](https://jupyterbook.org/v1/start/build.html)
