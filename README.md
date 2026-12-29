# arXiv's 2025 rule on computer science review and position papers

Code, monthly counts and result tables for the paper *"After arXiv's 2025 Rule on Computer Science Review and Position Papers: An Interrupted Time Series with Control Sections and Other Preprint Servers"* by Kristina Shimanayeva.

**Question.** On 31 October 2025 arXiv announced that review articles and position papers in computer science must pass peer review before submission. What happened to their share among new papers, and did they move to other preprint servers?

## Files

| File | What it is |
|---|---|
| `arxiv_rule_study.ipynb` | Full pipeline for Google Colab: metadata snapshot → title rule → validation → monthly counts → models |
| `title_rule.py` | The frozen title rule, `kind(title, primary_category)` |
| `analysis.py` | Models, tables and figures from the files in `data/` (a few seconds, no downloads) |
| `data/arxiv_monthly_series.csv` | Monthly counts by section, January 2023 – December 2026 (December is incomplete) |
| `data/cs_categories.csv`, `data/cs_weekly.csv` | Counts by CS category (year before and after) and by week |
| `data/openalex_monthly_long.csv` | Monthly counts of CS preprints by server; `rev` = review words in the title, `all` = all |
| `data/openalex_queries.txt` | The exact OpenAlex queries |
| `results/` | `results.json` (every estimate), `tables.md`, `validation.json` |
| `figures/` | The four figures of the paper |

## Run

Models and figures only:

```
pip install -r requirements.txt
python analysis.py
```

Everything from the raw metadata: [open the notebook in Colab](https://colab.research.google.com/github/krrrrqqqq/arxiv-rule-study/blob/main/arxiv_rule_study.ipynb) and run all cells (about 15 minutes, about 6 GB of disk). The notebook fetches the other files from this repository by itself.

## Columns of `arxiv_monthly_series.csv`

`g` – section by primary category; `_x` marks papers with a non-CS primary section and a CS cross-listing. `ym` – month of the first version. `n` – new papers. `rev` – papers marked by the title rule, split into `sv` survey, `rv` review, `ov` overview, `po` position. `d` – marked only in the abstract. `sy` – other review-like title words. `rvp`, `rvc`, `rvj` – marked papers with any evidence of publication, with a comment, with a journal reference or DOI. `nrp`, `nrc` – the same evidence for all other papers.

## Limits

* The title rule is precise (0.89) but finds a little under half of all reviews and position papers before the rule and about a fifth after it (recall 0.46 and 0.21 from both validation samples together; 0.56 and 0.24 from the main sample alone).
* The reference labels behind these figures were assigned by a language model from titles and key abstract sentences. They are not human labels.
* The data show papers that appeared, not submissions.

## Data sources

* arXiv metadata: Kaggle dataset `Cornell-University/arxiv`, version 318. Check the licence on the dataset page before reuse.
* OpenAlex (openalex.org), queried on 29 December 2026.

Only aggregate counts are stored here. The repository contains no lists of marked papers and no author data.
