"""data_processor.py — load, preprocess and analyse the housing dataset."""

import json
import pandas as pd
import numpy as np


class DataProcessor:

    TARGET = 'price_rub'

    # ── Public API ────────────────────────────────────────────────────────────

    def load(self, filepath: str) -> pd.DataFrame:
        df = pd.read_csv(filepath)
        return df

    def preprocess(self, df: pd.DataFrame):
        info = {}
        original_shape = df.shape

        # 1. Drop duplicates
        before = len(df)
        df = df.drop_duplicates()
        info['duplicates_removed'] = before - len(df)

        # 2. Drop id column if present (not a feature)
        if 'id' in df.columns:
            df = df.drop(columns=['id'])

        # 3. Separate numeric / categorical
        num_cols = df.select_dtypes(include='number').columns.tolist()
        cat_cols = df.select_dtypes(include='object').columns.tolist()

        # 4. Fill missing numerics with median
        missing_before = df.isnull().sum().sum()
        for col in num_cols:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].median())

        # 5. Fill missing categoricals with mode
        for col in cat_cols:
            if df[col].isnull().any():
                df[col] = df[col].fillna(df[col].mode()[0])

        missing_after = df.isnull().sum().sum()
        info['missing_filled'] = int(missing_before - missing_after)

        # 6. Remove outliers from target using IQR
        if self.TARGET in df.columns:
            q1 = df[self.TARGET].quantile(0.01)
            q3 = df[self.TARGET].quantile(0.99)
            before = len(df)
            df = df[(df[self.TARGET] >= q1) & (df[self.TARGET] <= q3)]
            info['outliers_removed'] = before - len(df)

        # 7. Feature engineering
        if 'year_built' in df.columns:
            df['building_age'] = 2024 - df['year_built']

        if 'floor' in df.columns and 'total_floors' in df.columns:
            df['floor_ratio'] = df['floor'] / df['total_floors'].replace(0, 1)

        if 'area_sqm' in df.columns and 'rooms' in df.columns:
            df['area_per_room'] = df['area_sqm'] / df['rooms'].replace(0, 1)

        # 8. One-hot encode categoricals (drop first to avoid multicollinearity)
        df = pd.get_dummies(df, columns=cat_cols, drop_first=True)

        info['original_shape'] = list(original_shape)
        info['final_shape'] = list(df.shape)
        info['features'] = [c for c in df.columns if c != self.TARGET]
        info['num_cols'] = num_cols
        info['cat_cols'] = cat_cols

        return df, info

    def get_stats(self, df: pd.DataFrame, preprocessing_info: dict) -> dict:
        target = self.TARGET
        stats = {
            'rows': len(df),
            'columns': len(df.columns),
            'target_mean': int(df[target].mean()) if target in df.columns else None,
            'target_median': int(df[target].median()) if target in df.columns else None,
            'target_min': int(df[target].min()) if target in df.columns else None,
            'target_max': int(df[target].max()) if target in df.columns else None,
            'duplicates_removed': preprocessing_info.get('duplicates_removed', 0),
            'missing_filled': preprocessing_info.get('missing_filled', 0),
            'outliers_removed': preprocessing_info.get('outliers_removed', 0),
            'new_features': ['building_age', 'floor_ratio', 'area_per_room'],
            'original_shape': preprocessing_info.get('original_shape', []),
            'final_shape': preprocessing_info.get('final_shape', []),
        }
        return stats

    def get_charts(self, df: pd.DataFrame) -> dict:
        charts = {}
        target = self.TARGET

        # --- Price distribution (histogram) ---
        if target in df.columns:
            prices = df[target].values
            hist, edges = np.histogram(prices, bins=40)
            charts['price_hist'] = {
                'counts': hist.tolist(),
                'edges': edges.tolist(),
            }

        # --- Correlation heatmap (top numeric features) ---
        num_df = df.select_dtypes(include='number')
        corr = num_df.corr()
        if target in corr.columns:
            top_feats = (
                corr[target].abs().drop(target, errors='ignore')
                .nlargest(10).index.tolist()
            )
            top_feats = top_feats + [target]
            sub_corr = corr.loc[top_feats, top_feats]
            charts['correlation'] = {
                'labels': top_feats,
                'matrix': np.round(sub_corr.values, 3).tolist(),
            }

        # --- Area vs Price scatter (sample) ---
        if 'area_sqm' in df.columns and target in df.columns:
            sample = df[['area_sqm', target]].sample(min(1500, len(df)), random_state=1)
            charts['area_price'] = {
                'x': sample['area_sqm'].tolist(),
                'y': sample[target].tolist(),
            }

        # --- Building age vs Price ---
        if 'building_age' in df.columns and target in df.columns:
            sample = df[['building_age', target]].sample(min(1500, len(df)), random_state=2)
            charts['age_price'] = {
                'x': sample['building_age'].tolist(),
                'y': sample[target].tolist(),
            }

        return charts
