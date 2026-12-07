# Autism screening questionnaire reduction

Research code for CSC 467/667. This project reproduces a questionnaire-derived screening classification; it does not diagnose autism or provide a validated clinical tool.

## Run the project
1. Download this repository using Code > Download ZIP, extract it, and open the extracted folder in a terminal. Install Python 3.13 (recommended). The archived experiment environment is recorded in `results/tables/environment.csv`.
2. Create an isolated environment: `python -m venv .venv` (use `python3` where needed).
3. Activate it: Windows Command Prompt: `.venv\Scripts\activate.bat`; macOS/Linux: `source .venv/bin/activate`. Windows PowerShell: `.\.venv\Scripts\Activate.ps1`.
4. Install dependencies: `python -m pip install -r requirements.txt`.
5. Start JupyterLab: `python -m jupyter lab`. Open `ASD_Machine_Learning_Seven_Stages.ipynb`, choose the environment's Python kernel, and select Run > Run All Cells. The notebook trains and evaluates all eight models, tunes one parameter each, generates figures and CSV files, and demonstrates a held-out prediction. Full experiments can take time; run all cells in order. `ASD_Original_Presentation_Clean.ipynb` is a condensed version without regenerated plots.
6. Separately, run `python leakage_experiment.py` from the activated terminal. This reproduces the deliberately leaky comparison, saves ten paired accuracies and a figure to `results/leakage/`, and is excluded from valid model comparisons.

## Outputs
- `results/tables/all_runs.csv`: 2,240 ML runs plus 280 majority baseline runs.
- `summary_by_split.csv` and `reference_80_20.csv`: means and sample standard deviations.
- `selected_questions.csv`: selected features and partition sizes.
- `reference_confusion_counts.csv`: seed-42 examples, not aggregated confusion matrices.
- `results/figures/`: baseline graphs and confusion matrices.
- `results/tuned/`: 80 matched fixed/tuned comparisons and tuning chart.
- `results/leakage/`: supplementary controlled leakage demonstration (reconstructed and verified from presentation protocol).

## Data and attribution
F. Thabtah, *Autistic Spectrum Disorder Screening Data for Children*, UCI Machine Learning Repository, 2017, https://doi.org/10.24432/C5659W. Original ARFF file is unmodified; UCI lists it as CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Dataset attribution applies to the data; no separate license is asserted for team-authored code. Review public distribution with all contributors before publishing.

## Scope and limitations
290 records after duplicate removal; stratified repeated holdouts with seeds 42–51, seven train/test ratios, and four question counts. The target is the thresholded sum of all ten items. Feature selection is fitted on training data only; tuning uses training-only cross-validation. Selected questions may differ by split, and overlapping test partitions are not independent cohorts. No external clinical validation was performed.
