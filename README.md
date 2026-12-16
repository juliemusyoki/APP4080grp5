# Supply Chain ML Comparison

Group project for the Version Control practical (GitHub Collaboration & Pull Requests).
We compare 9 classifiers, 7 regressors and a neural network (RNN) on the DataCo Global
supply chain dataset (~180,000 orders) to predict fraud, late delivery, sales and order quantity.

Dataset: https://data.mendeley.com/datasets/8gx2fvg2k6/5 (CC BY 4.0)

## Team and contributions

| Member | GitHub | Branch | Contribution | Pull request |
|---|---|---|---|---|
| Juliet Musyoki | @juliemusyoki | `feature/classification` | 9 classifiers for fraud and late delivery (`classification.py`) | #__ |
| Anne Mirie | @magenta28 | `feature/regression` | 7 regressors for sales and quantity (`regression.py`) | #__ |
| Nicola Kodula | @nkodula | `feature/rnn-comparison` | RNN model (`rnn.py`) | #__ |

(Fill in the PR numbers from the repository's Pull requests tab.)

## Repository contents

| File | Purpose |
|---|---|
| `common.py` | Shared data loading, cleaning, target definitions and train/test split |
| `classification.py` | Classification models and evaluation (accuracy, recall, F1) |
| `regression.py` | Regression models and evaluation (MAE, RMSE) |
| `rnn.py` | Neural network (RNN) models and evaluation |
| `classification_*_results.csv`, `regression_*_results.csv`, `rnn_results.csv` | Saved results of each script |
| `final_comparison.md` | Combined results, discussion and conclusion |
| `requirements.txt` | Python packages needed |

## How to run

```bash
pip install -r requirements.txt
# download DataCoSupplyChainDataset.csv into this folder (not included: too large)
python classification.py
python regression.py
python rnn.py
```

Note: classification runs on a 5,000-row sample (set by `SAMPLE` in `classification.py`) so that SVM and kNN finish quickly; regression uses the full dataset.

## Collaboration workflow

- Each member worked on their own feature branch.
- Changes were submitted as Pull Requests, reviewed by a teammate and merged through the GitHub UI.
- Review pairs: B reviews A, C reviews B, A reviews C.

## Results

See [final_comparison.md](final_comparison.md).

## Challenges and how we solved them

- **Unrelated Git histories:** our local folder began as a clone of a reference repository, so pushing to the new group repository was rejected. We pulled with `--allow-unrelated-histories`, which created a conflict in `README.md` that we resolved by hand.
- **Files committed by mistake:** the large dataset CSV and `__pycache__` were staged because there was no `.gitignore`. We unstaged them and added a `.gitignore`.
- **Missing pull request:** one teammate's work was pushed to a branch but no pull request had been opened, so it could not be reviewed or merged until a PR was created.
