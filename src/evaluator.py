"""
Оценка качества признаков через 5-fold Stratified CV CatBoost.
Отбирает топ-N признаков по средней важности по фолдам.
Сохраняет финальный output/train.csv и output/test.csv.
"""

from __future__ import annotations

import shutil
from pathlib import Path

import catboost
import numpy as np
import pandas as pd
from loguru import logger
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold


class FeatureEvaluator:
    TEMP_TRAIN = "_temp_features_train.csv"
    TEMP_TEST = "_temp_features_test.csv"

    def __init__(self, data_dir: Path, output_dir: Path):
        self.data_dir = data_dir
        self.output_dir = output_dir

    def evaluate_and_select(self, top_n: int = 5) -> tuple[float, list[str]]:
        train_df, test_df = self._load_temp_files()
        id_col, target_col, feat_cols = self._parse_columns(train_df, test_df)
        if not feat_cols:
            raise ValueError("Нет общих признаков между train и test.")
        logger.info(f"Оцениваем {len(feat_cols)} признаков через 5-fold CV...")
        X = train_df[feat_cols].copy()
        y = train_df[target_col]
        cat_idx = self._detect_cat_features(X, feat_cols)
        X = self._prepare_X(X, feat_cols, cat_idx)
        cv_auc, mean_importance = self._run_cv(X, y, feat_cols, cat_idx)
        importance_series = pd.Series(mean_importance, index=feat_cols).sort_values(ascending=False)
        logger.info(f"Важность признаков:\n{importance_series.to_string()}")
        top_features = importance_series.head(top_n).index.tolist()
        logger.success(f"CV ROC-AUC = {cv_auc:.5f} | Топ-{top_n}: {top_features}")
        return cv_auc, top_features

    def backup_round(self, round_num: int) -> None:
        for name in [self.TEMP_TRAIN, self.TEMP_TEST]:
            src = self.data_dir / name
            if src.exists():
                dst = self.data_dir / f"_round{round_num}_{name}"
                shutil.copy2(src, dst)
                logger.debug(f"Backup: {src.name} -> {dst.name}")

    def restore_round(self, round_num: int) -> None:
        for name in [self.TEMP_TRAIN, self.TEMP_TEST]:
            src = self.data_dir / f"_round{round_num}_{name}"
            if src.exists():
                shutil.copy2(src, self.data_dir / name)
                logger.debug(f"Restore: {src.name} -> {name}")

    def save_final_output(self, top_features: list[str]) -> None:
        train_df, test_df = self._load_temp_files()
        id_col, target_col, _ = self._parse_columns(train_df, test_df)
        available = [f for f in top_features if f in train_df.columns and f in test_df.columns]
        if len(available) < len(top_features):
            logger.warning(f"Часть признаков недоступна: {set(top_features) - set(available)}")
        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_train = train_df[[id_col, target_col] + available].copy()
        out_test = test_df[[id_col] + available].copy()
        out_train.to_csv(self.output_dir / "train.csv", index=False)
        out_test.to_csv(self.output_dir / "test.csv", index=False)
        logger.success(
            f"Сохранено:\n"
            f"  output/train.csv -> {out_train.shape} | {out_train.columns.tolist()}\n"
            f"  output/test.csv  -> {out_test.shape}  | {out_test.columns.tolist()}"
        )

    def temp_files_exist(self) -> bool:
        for name in [self.TEMP_TRAIN, self.TEMP_TEST]:
            p = self.data_dir / name
            if not p.exists():
                return False
            try:
                df = pd.read_csv(p, nrows=2)
                if df.empty or len(df.columns) < 2:
                    return False
            except Exception:
                return False
        return True

    def cleanup(self) -> None:
        for name in [
            self.TEMP_TRAIN, self.TEMP_TEST,
            f"_round1_{self.TEMP_TRAIN}", f"_round1_{self.TEMP_TEST}",
            f"_round2_{self.TEMP_TRAIN}", f"_round2_{self.TEMP_TEST}",
        ]:
            p = self.data_dir / name
            if p.exists():
                p.unlink(missing_ok=True)
        logger.debug("Временные файлы удалены.")

    def _load_temp_files(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        return (
            pd.read_csv(self.data_dir / self.TEMP_TRAIN),
            pd.read_csv(self.data_dir / self.TEMP_TEST),
        )

    def _parse_columns(self, train_df, test_df):
        id_col = train_df.columns[0]
        target_col = "target"
        if target_col not in train_df.columns:
            raise ValueError("В temp train-файле нет колонки target.")
        exclude = {id_col, target_col}
        feat_cols = [c for c in train_df.columns if c not in exclude and c in test_df.columns]
        return id_col, target_col, feat_cols

    @staticmethod
    def _detect_cat_features(X, feat_cols):
        return [i for i, col in enumerate(feat_cols) if X[col].dtype == object or str(X[col].dtype) == "category"]

    @staticmethod
    def _prepare_X(X, feat_cols, cat_idx):
        X = X.copy()
        cat_cols = {feat_cols[i] for i in cat_idx}
        for col in feat_cols:
            if col in cat_cols:
                X[col] = X[col].astype(str).fillna("__NA__")
            else:
                X[col] = pd.to_numeric(X[col], errors="coerce").fillna(-999)
        return X

    def _run_cv(self, X, y, feat_cols, cat_idx):
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.zeros(len(X))
        fold_imp = []
        for fold_n, (tr_idx, val_idx) in enumerate(skf.split(X, y), 1):
            X_tr, X_val = X.iloc[tr_idx], X.iloc[val_idx]
            y_tr, y_val = y.iloc[tr_idx], y.iloc[val_idx]
            model = catboost.CatBoostClassifier(
                iterations=300, learning_rate=0.05, depth=6,
                random_seed=42, verbose=0, early_stopping_rounds=30,
                eval_metric="AUC",
                cat_features=cat_idx if cat_idx else None,
                thread_count=-1,
            )
            model.fit(X_tr, y_tr, eval_set=(X_val, y_val), verbose=False)
            oof[val_idx] = model.predict_proba(X_val)[:, 1]
            fold_imp.append(model.get_feature_importance())
            logger.debug(f"  Fold {fold_n}/5 AUC = {roc_auc_score(y_val, oof[val_idx]):.5f}")
        return roc_auc_score(y, oof), np.mean(fold_imp, axis=0)