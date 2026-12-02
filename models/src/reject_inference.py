import numpy as np
from sklearn.semi_supervised import SelfTrainingClassifier
from xgboost import XGBClassifier

def train_semi(X_l, y_l, X_u):
    model = SelfTrainingClassifier(XGBClassifier(n_estimators=200))
    X = np.vstack([X_l, X_u])
    y = np.concatenate([y_l, [-1]*len(X_u)])
    model.fit(X,y)
    return model