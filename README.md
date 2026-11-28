What it does

Data: It generates 8,000 synthetic customers with a realistic churn mechanism, plus injected missing values and outliers. SciPy's brentq calibrates the churn rate to 27%.
Preprocessing: The split happens first. Imputation, clipping, feature engineering, one-hot encoding and scaling are fit on the training set only, so nothing leaks from validation or test.
EDA: Matplotlib figures cover target balance, distributions by churn, churn rates with Wilson confidence intervals, a Spearman correlation matrix and a churn-by-tenure curve.
Statistics: SciPy tests include Welch t, Mann-Whitney, Levene, chi-square, Fisher exact, Kruskal-Wallis and a bootstrap confidence interval. It reports effect sizes (Cohen's d, Cramér's V) and corrects p-values with Benjamini-Hochberg.
PyTorch model: An MLP with BatchNorm and Dropout, trained with AdamW, a learning-rate scheduler, gradient clipping and early stopping.
Evaluation: It produces ROC and precision-recall curves, calibration, a confusion matrix and permutation importance. The decision threshold is tuned on validation only. The network is compared with a logistic regression baseline, and a retention-campaign profit simulation is included.

pip install -r requirements.txt
python main.py                      # or: --epochs 40 --seed 7 --n-customers 20000
pytest -q

To use real data, swap generate_customers(...) in main.py for pd.read_csv(...) and adjust the column lists at the top of src/preprocessing.py and src/stats_tests.py.
