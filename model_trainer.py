"""model_trainer.py — train a RandomForest regressor and return metrics + charts."""

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib
import os


class ModelTrainer:

    TARGET = 'price_rub'
    MODEL_PATH = 'model.pkl'

    def train(self, df: pd.DataFrame):
        if self.TARGET not in df.columns:
            raise ValueError(f'Target column "{self.TARGET}" not found.')

        X = df.drop(columns=[self.TARGET])
        y = df[self.TARGET]

        # Train / test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Model: Random Forest (fast, interpretable, handles mixed data)
        model = RandomForestRegressor(
            n_estimators=150,
            max_depth=12,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=42,
        )
        model.fit(X_train, y_train)

        # Save model
        joblib.dump(model, self.MODEL_PATH)

        # Predictions
        y_pred = model.predict(X_test)

        # Metrics
        mae  = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2   = float(r2_score(y_test, y_pred))
        mape = float(np.mean(np.abs((y_test - y_pred) / np.clip(np.abs(y_test), 1, None))) * 100)

        metrics = {
            'mae':  round(mae, 0),
            'rmse': round(rmse, 0),
            'r2':   round(r2, 4),
            'mape': round(mape, 2),
            'train_size': len(X_train),
            'test_size':  len(X_test),
            'n_features': X.shape[1],
            'model_name': 'Random Forest Regressor',
        }

        # Feature importance (top 15)
        importances = model.feature_importances_
        feat_names  = X.columns.tolist()
        fi_series   = pd.Series(importances, index=feat_names).nlargest(15)
        feature_importance = {
            'features': fi_series.index.tolist(),
            'values':   [round(v, 4) for v in fi_series.values.tolist()],
        }

        # Actual vs Predicted chart (sample 400)
        idx = np.random.default_rng(0).choice(len(y_test), min(400, len(y_test)), replace=False)
        predictions_chart = {
            'actual':    np.array(y_test)[idx].tolist(),
            'predicted': y_pred[idx].tolist(),
        }

        return metrics, feature_importance, predictions_chart
