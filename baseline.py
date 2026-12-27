import json
from pathlib import Path
import sklearn
from sklearn.datasets import load_iris
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

SEED = 42
data = load_iris()
X_train, X_test, y_train, y_test = train_test_split(data.data, data.target, test_size=0.2, stratify=data.target, random_state=SEED)
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
models = {}
models["dummy"] = DummyClassifier(strategy="most_frequent")
models["logistic"] = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, random_state=SEED))
models["forest"] = RandomForestClassifier(n_estimators=100, random_state=SEED)
scores = {name: float(cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy").mean()) for name, model in models.items()}
best_name = max(scores, key=scores.get)
best = models[best_name]
best.fit(X_train, y_train)
predictions = best.predict(X_test)
report = {}
report["dataset"] = "Iris (scikit-learn)"
report["seed"] = SEED
report["sklearn_version"] = sklearn.__version__
report["cv_accuracy"] = scores
report["selected_model"] = best_name
report["test_accuracy"] = float(accuracy_score(y_test, predictions))
report["test_macro_f1"] = float(f1_score(y_test, predictions, average="macro"))
report["confusion_matrix"] = confusion_matrix(y_test, predictions).tolist()
report["classes"] = data.target_names.tolist()
report["protocol"] = "Stratified 80/20 split; 5-fold CV on training data; test evaluated after selection."
report["limitation"] = "Small, single benchmark; results are not evidence of general real-world performance."
with open("results.json", "w", encoding="utf-8") as output:
    json.dump(report, output, indent=2)
print(json.dumps(report, indent=2))
