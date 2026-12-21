# AIML Review Notes

Interactive exam-revision notes for a graduate machine learning course, covering Lectures 01–03. The notes are written in Traditional Chinese, with English terms given alongside.

**[Open the notes](https://claude.ai/artifact/WazLBp9hqQUeBahoKUvAfq)**, or download `index.html` and open it in a browser. The page is a single file; it needs an internet connection to load KaTeX and fonts.

![Opening screen of the notes](docs/preview.png)

## What is covered

| Part | Topics |
|---|---|
| Maths primer | Projection, eigen-decomposition and PCA, gradient and Hessian, conditional expectation, Hoeffding, MLE/MAP, KL divergence |
| Lecture 01: Foundations | Risk, Bayes predictor, bias–variance, k-NN, model selection, PAC learning, linear regression |
| Lecture 02: Regularization, kernels, optimization | Convexity, ridge and Lasso, RKHS and kernel ridge, gradient descent and variants, SGD, KKT and duality |
| Lecture 03: Classification | Metrics and ROC, surrogate losses, SVM, decision trees, random forests and boosting, multi-class |
| Beyond the lectures | XGBoost, logistic regression, Naive Bayes and LDA, class imbalance and calibration, Adam, tuning and SHAP, double descent |

Each section goes from concept to derivation, worked example, common pitfalls and practice questions. The page also has:

- **24 interactive figures**, such as learning rate, bias–variance, SVM and AdaBoost round by round
- **25 charts from classic datasets**, such as Iris, Digits, Wine and the Challenger O-rings, with scikit-learn parameter tables for the main models
- **44 multiple-choice questions** with instant feedback: 36 on the lectures and 8 on the extra topics

Material that is not in the lectures is marked 補充 (supplementary).

## Repository layout

```
index.html              Built page; do not edit by hand
src/                    Page source, joined in filename order
src/cases.js            Drawing code for the dataset charts
data/cases.json         Results of the dataset experiments
scripts/experiments.py  Runs the experiments and writes data/cases.json
scripts/build.py        Builds index.html
scripts/check.js        Checks formulas, links and section structure
```

## Build

```bash
pip install -r requirements.txt
npm install

python scripts/experiments.py   # optional: rerun the experiments
python scripts/build.py         # write index.html
npm run check                   # validate the result
```

`build.py` compares the defaults in the parameter tables with the installed scikit-learn and stops if they differ.

## Adding a lecture

1. Add `src/50_lecture04.html`, using an existing lecture file as the template. The navigation is generated from the headings.
2. Add any dataset chart to `scripts/experiments.py`, `scripts/build.py` and `src/cases.js`.
3. Update the course map in `00_head_map.html`, and the comparison table, mock exam and formula sheet in `90_review.html`.
4. Build, check and commit `index.html` with the source.

## Notes

- These are unofficial study notes. The lecture slides are not included. Two suspected typos in the slides are listed at the end of the page.
- The mock questions are original, not past exam papers.
- The notes were written with the help of Claude. Check anything important against the course material.
