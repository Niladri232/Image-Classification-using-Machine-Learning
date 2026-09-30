from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC


def build_models(random_state: int = 42):
    return {
        "SVM_RBF": SVC(
            kernel="rbf",
            C=10.0,
            gamma="scale",
            probability=False,
            random_state=random_state,
        ),
        "Random_Forest": RandomForestClassifier(
            n_estimators=300,
            max_features="sqrt",
            n_jobs=-1,
            random_state=random_state,
            class_weight="balanced",
        ),
        "Logistic_Regression": LogisticRegression(
            C=1.0,
            max_iter=2000,
            solver="lbfgs",
            random_state=random_state,
        ),
    }
