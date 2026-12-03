<<<<<<< HEAD
# Supply Chain ML Comparison: Group Project

Group project for the Version Control practical (GitHub Collaboration & Pull Requests).
We compare 9 classifiers, 7 regressors and a neural network (RNN) on the DataCo Global
supply chain dataset (~180k orders) to predict fraud, late delivery, sales and order quantity.

Dataset: https://data.mendeley.com/datasets/8gx2fvg2k6/5 (CC BY 4.0)

## Team and contributions

| Member | GitHub | Branch | Files | Issue / PR |
|---|---|---|---|---|
|Juliet Musyoki | @juliemusyoki | `feature/classification` | `classification.py`, `classification_*_results.csv` | #1 / PR #__ |
|Anne Mirie | @magenta28 | `feature/regression` | `regression.py`, `regression_*_results.csv` | #2 / PR #__ |
|Nicola Kodula | @nkodula | `feature/rnn-comparison` | `rnn.py`, `final_comparison.md` | #3 / PR #__ |

## Workflow we followed

1. `main` is protected by convention: nobody commits directly to it after the initial setup.
2. Each member works on their own feature branch and adds their own files.
3. Every change goes through a Pull Request with a description (see PR template).
4. Each PR is reviewed by a teammate (A reviews C, B reviews A, C reviews B) and approved before merging.
5. All merges are done through the GitHub UI, in this order: A, then B, then C.

## How to run

```bash
pip install -r requirements.txt
# download DataCoSupplyChainDataset.csv into this folder
python classification.py
python regression.py
python rnn.py
```

## Results summary

See `final_comparison.md`.

## Notes on challenges

(Fill in at the end: any merge conflicts, review changes requested and how we resolved them.)
=======
# APP4080grp5
>>>>>>> 3ddc7b51750a183ae2e22702ca07b15c57c0dc0d
