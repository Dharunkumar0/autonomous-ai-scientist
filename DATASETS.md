# Public dataset fixtures and attribution

The two CSV fixtures below contain only public educational benchmark data. They are not user uploads, production data or independently reserved final test sets. All feature values and numeric class labels were verified against the installed scikit-learn 1.8.0 datasets before publication.

## iris_sample.csv

- R. A. Fisher (1936), Iris dataset, UCI Machine Learning Repository: https://doi.org/10.24432/C56C76
- Upstream licence: Creative Commons Attribution 4.0 International (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/
- Exported from scikit-learn's load_iris(as_frame=True): https://scikit-learn.org/1.8/modules/generated/sklearn.datasets.load_iris.html
- Changes relative to upstream: uses scikit-learn's corrected version, named features and zero-based numeric class labels, exported as CSV. There are 150 rows, four features and one target column.

## wine_sample.csv

- Stefan Aeberhard and M. Forina (1992), Wine dataset, UCI Machine Learning Repository: https://doi.org/10.24432/C5PC7J
- Upstream licence: Creative Commons Attribution 4.0 International (CC BY 4.0): https://creativecommons.org/licenses/by/4.0/
- Exported from scikit-learn's load_wine(as_frame=True): https://scikit-learn.org/1.8/modules/generated/sklearn.datasets.load_wine.html
- Changes relative to upstream: scikit-learn's named features and zero-based numeric class labels, exported as CSV. There are 178 rows, 13 features and one target column.

The CSVs are separate from the application code. Their underlying dataset licences and attribution apply. Other UCI datasets are fetched at runtime only when compatible with the selected task and source checks; their provenance and observed licence are recorded per run. No proprietary weights, API credentials, or private uploaded data are included.

