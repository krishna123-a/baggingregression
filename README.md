# baggingregression

import numpy as np

from sklearn.datasets import make_regression
from sklearn.model_selection import train_test_split

from sklearn.tree import DecisionTreeRegressor

from sklearn.ensemble import BaggingRegressor

from sklearn.metrics import mean_squared_error, r2_score

# Create regression dataset
X, y = make_regression(
    n_samples=5000,
    n_features=10,
    noise=20,
    random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# Single Tree
single_tree = DecisionTreeRegressor(
    random_state=42
)

single_tree.fit(X_train, y_train)

# Bagging
bagging_reg = BaggingRegressor(
    estimator=DecisionTreeRegressor(),
    n_estimators=100,
    max_samples=1.0,
    bootstrap=True,
    oob_score=True,
    random_state=42,
    n_jobs=-1
)

bagging_reg.fit(X_train, y_train)

# Predictions
single_pred = single_tree.predict(X_test)
bagging_pred = bagging_reg.predict(X_test)

# Evaluation
def evaluate_regression(name, actual, predicted):

    rmse = np.sqrt(
        mean_squared_error(actual, predicted)
    )

    r2 = r2_score(actual, predicted)

    print("\n", name)
    print("RMSE:", rmse)
    print("R2 Score:", r2)


evaluate_regression(
    "Single Tree",
    y_test,
    single_pred
)

evaluate_regression(
    "Bagging Regressor",
    y_test,
    bagging_pred
)

print("OOB Score:", bagging_reg.oob_score_)
