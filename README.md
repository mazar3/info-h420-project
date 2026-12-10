# INFO-H420 — Project on Responsible AI

Group project for INFO-H420 (ULB). We study a classifier that predicts whether someone earns more than 50K on the UCI Adult dataset, and look at its sustainability, fairness, privacy and explainability.

## Setup

Use Python 3.12.

```sh
git clone https://github.com/mazar3/info-h420-project.git
cd info-h420-project
python3.12 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python notebooks/common.py         # quick check, prints the test accuracy
```

Then open the notebooks with `jupyter lab` or VS Code, using the `.venv` kernel.

Section 2 also runs the Green Software Foundation Impact Framework with `npx -p @grnsft/if@1.1.1 if-run`, so it needs Node.js.

Section 7 calls a local LLM through [Ollama](https://ollama.com). Install it, run `ollama pull llama3.1`, and keep Ollama running while you use the notebook: it serves an OpenAI-compatible API at `http://localhost:11434/v1`. The notebook uses temperature 0, but the wording of the answers can still differ slightly between machines.

## Shared base

`notebooks/common.py` gives every part the same data, split, classifier and privacy mechanism, so the parts can be done in parallel:

```python
from common import load_data, split, X_y, make_classifier, privatize, TARGET

data = load_data()                    # cleaned data, Age binarized (<=35 Younger, >35 Older)
train, val, test = split(data)        # fixed 70/15/15 split
model = make_classifier().fit(*X_y(train))          # "the classifier"

private = privatize(data, epsilon=1.0)              # Age and Sex after randomized response
p_train, p_val, p_test = split(private)             # same rows as the original split
private_model = make_classifier().fit(*X_y(p_train))  # "the private classifier"
real_values = data.loc[p_test.index]                # real Age/Sex, for the auditor
```

If you need to change `common.py`, tell the group first: every part depends on it.

## Parts

One notebook per section in `notebooks/`, named after the section (`3_fairness.ipynb`, …). Only edit your own notebooks.

| Part | Sections |
|---|---|
| 1 | Classification |
| 2 | Sustainability |
| 3 | Fairness |
| 4 | Privacy |
| 5 | Privacy and fairness |
| 6 | Explainability |
| 7 | Explainability and LLMs |
| 8 | Free exploration |

## Report

The LaTeX report is in `report/`, with one file per section in `report/content/chapters/`. Put figures in `report/figures/`. To build the PDF, run `latexmk` inside `report/` (needs a TeX distribution with biber). It writes `INFOH420_Group-P13_Project-report.pdf`.

## Data

`data/adult.data`: Becker, B. & Kohavi, R. (1996). *Adult* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5XW20 — CC BY 4.0.
