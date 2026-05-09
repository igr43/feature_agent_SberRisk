"""
Главный агент: сканирует схему → генерирует признаки (2 раунда) →
выбирает лучший набор → сохраняет результат.
При неудаче всех попыток LLM запускает детерминированный fallback.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import catboost
import pandas as pd
import numpy as np
from loguru import logger
from langchain_gigachat.chat_models import GigaChat
from langchain_core.messages import HumanMessage, SystemMessage

from .evaluator import FeatureEvaluator
from .prompts import (
    BRAINSTORM_PROMPT,
    BRAINSTORM_ROUND2_HINT,
    CODE_GEN_PROMPT,
    FIX_PROMPT,
    SCRIPT_TEMPLATE,
    SYSTEM_CODE_ENGINEER,
)


class TabularFeatureAgent:
    """
    Двухраундовый LLM-агент для Feature Engineering.
    Раунд 1: базовые осмысленные признаки.
    Раунд 2: нестандартные / взаимодействия.
    Финал: лучший раунд по CV ROC-AUC → output/.
    """

    def __init__(self, data_dir: str = "data", output_dir: str = "output"):
        self.data_dir = Path(data_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.evaluator = FeatureEvaluator(self.data_dir, self.output_dir)

        credentials = os.getenv("GIGACHAT_CREDENTIALS")
        if not credentials:
            raise RuntimeError("Отсутствует GIGACHAT_CREDENTIALS в .env")

        self.llm = GigaChat(
            credentials=credentials,
            model="GigaChat-2-Max",
            verify_ssl_certs=False,
            profanity_check=False,
            scope=os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_CORP"),
            temperature=0.05,
            timeout=180,
        )

        # Кэш контекста (вычисляется один раз)
        self._context: str | None = None
        self._stats: str | None = None
        self._id_col: str | None = None

    # ─────────────────────────────────────────────────────────────────────────
    # Точка входа
    # ─────────────────────────────────────────────────────────────────────────

    def run(self) -> None:
        logger.info("═══════════════════════════════════════════════")
        logger.info("  TabularFeatureAgent — старт                  ")
        logger.info("═══════════════════════════════════════════════")

        context = self._build_context()
        self._id_col = self._detect_id_col()

        best_auc = -1.0
        best_features: list[str] = []
        best_round: int = -1

        for round_num in (1, 2):
            logger.info(f"\n{'─'*47}")
            logger.info(f"  РАУНД {round_num}")
            logger.info(f"{'─'*47}")

            result = self._run_round(round_num, context)
            if result is None:
                logger.warning(f"Раунд {round_num} не дал результатов, продолжаем...")
                continue

            auc, features = result
            if auc > best_auc:
                best_auc = auc
                best_features = features
                best_round = round_num
                self.evaluator.backup_round(round_num)
                logger.success(f"★ Новый лучший результат: AUC = {best_auc:.5f} (раунд {round_num})")

        # Финальное сохранение
        if best_features:
            logger.info(f"\nВосстанавливаем данные лучшего раунда ({best_round})...")
            self.evaluator.restore_round(best_round)
            self.evaluator.save_final_output(best_features)
        else:
            logger.error("Оба раунда LLM провалились → запускаем детерминированный fallback...")
            self._run_fallback()

        self.evaluator.cleanup()
        logger.info("═══════════════════════════════════════════════")
        logger.info("  Агент завершил работу                        ")
        logger.info("═══════════════════════════════════════════════")

    # ─────────────────────────────────────────────────────────────────────────
    # Один раунд генерации
    # ─────────────────────────────────────────────────────────────────────────

    def _run_round(
        self, round_num: int, context: str
    ) -> tuple[float, list[str]] | None:
        try:
            # Шаг 1: брейнсторм идей
            ideas = self._brainstorm(context, round_num)
            logger.info(f"[R{round_num}] Идеи признаков:\n{ideas[:600]}...")

            # Шаг 2: генерация кода по идеям
            first_response = self._generate_code(context, ideas, round_num)
            code = self._extract_code(first_response)

            # Шаг 3: запуск с автоисправлением
            success = self._execute_with_retries(
                code, context, round_num=round_num, max_retries=3
            )
            if not success:
                logger.error(f"[R{round_num}] Не удалось создать признаки после всех попыток.")
                return None

            # Шаг 4: оценка через CatBoost CV
            auc, features = self.evaluator.evaluate_and_select(top_n=5)
            return auc, features

        except Exception:
            logger.error(f"[R{round_num}] Критическая ошибка:\n{traceback.format_exc()}")
            return None

    # ─────────────────────────────────────────────────────────────────────────
    # LLM-вызовы
    # ─────────────────────────────────────────────────────────────────────────

    def _brainstorm(self, context: str, round_num: int) -> str:
        logger.info(f"[R{round_num}] Брейнсторм идей признаков...")
        hint = BRAINSTORM_ROUND2_HINT if round_num == 2 else ""
        prompt = BRAINSTORM_PROMPT.format(
            task_description="бинарная классификация — предсказание целевой переменной target",
            context=context[:5000],
            stats=self._stats or "",
            round2_hint=hint,
        )
        return self._call_llm([HumanMessage(content=prompt)])

    def _generate_code(self, context: str, ideas: str, round_num: int) -> str:
        logger.info(f"[R{round_num}] Генерация Python-кода...")
        template = SCRIPT_TEMPLATE.replace("{ID_COL}", self._id_col or "id")
        prompt = CODE_GEN_PROMPT.format(
            context=context[:4000],
            id_col=self._id_col or "id",
            feature_ideas=ideas[:3000],
            template=template,
        )
        messages = [
            SystemMessage(content=SYSTEM_CODE_ENGINEER),
            HumanMessage(content=prompt),
        ]
        return self._call_llm(messages)

    def _fix_code(self, context: str, error_log: str) -> str:
        # Собираем точные имена колонок всех CSV чтобы LLM не галлюцинировал
        col_info = []
        try:
            import os, pandas as pd
            for fpath in sorted(Path(self.data_dir).glob("*.csv")):
                df = pd.read_csv(fpath, nrows=1, sep=None, engine="python")
                col_info.append(f"{fpath.name}: {df.columns.tolist()}")
        except Exception:
            pass
        exact_cols = "\n".join(col_info)
        prompt = FIX_PROMPT.format(
            error_log=error_log[:2500],
            context=f"ТОЧНЫЕ ИМЕНА КОЛОНОК:\n{exact_cols}\n\n{context[:2000]}",
        )
        messages = [
            SystemMessage(content=SYSTEM_CODE_ENGINEER),
            HumanMessage(content=prompt),
        ]
        return self._call_llm(messages)

    def _call_llm(self, messages: list, retries: int = 3) -> str:
        import time
        for attempt in range(1, retries + 1):
            try:
                response = self.llm.invoke(messages)
                return response.content
            except Exception as e:
                logger.warning(f"GigaChat API ошибка (попытка {attempt}/{retries}): {e}")
                if attempt < retries:
                    time.sleep(5)
                else:
                    raise

    # ─────────────────────────────────────────────────────────────────────────
    # Выполнение кода
    # ─────────────────────────────────────────────────────────────────────────

    def _execute_with_retries(
        self,
        code: str,
        context: str,
        round_num: int,
        max_retries: int = 3,
    ) -> bool:
        current_code = code
        for attempt in range(1, max_retries + 1):
            label = f"R{round_num}/попытка{attempt}"
            logger.info(f"[{label}] Запуск скрипта...")

            ok, output = self._run_subprocess(current_code, timeout=240)

            if ok and self.evaluator.temp_files_exist():
                logger.success(f"[{label}] Скрипт выполнен успешно!")
                return True

            error_msg = output if not ok else "Temp-файлы не созданы (скрипт не сохранил результат)."
            logger.warning(f"[{label}] Ошибка:\n{error_msg[:1200]}")

            if attempt < max_retries:
                logger.info(f"[{label}] Запрашиваем исправление у GigaChat...")
                try:
                    fix_response = self._fix_code(context, error_msg)
                    current_code = self._extract_code(fix_response)
                except Exception as e:
                    logger.error(f"[{label}] GigaChat не ответил на запрос исправления: {e}")

        return False

    @staticmethod
    def _run_subprocess(code: str, timeout: int = 240) -> tuple[bool, str]:
        script = Path("_agent_runner.py")
        script.write_text(code, encoding="utf-8")
        try:
            result = subprocess.run(
                [sys.executable, str(script)],
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            output = (result.stdout + "\n" + result.stderr).strip()
            if result.returncode != 0:
                return False, output
            return True, output
        except subprocess.TimeoutExpired:
            return False, f"TimeoutExpired: скрипт работал более {timeout} сек."
        except Exception:
            return False, traceback.format_exc()
        finally:
            script.unlink(missing_ok=True)

    # ─────────────────────────────────────────────────────────────────────────
    # Контекст данных
    # ─────────────────────────────────────────────────────────────────────────

    def _build_context(self) -> str:
        if self._context is not None:
            return self._context

        parts = []

        # README
        readme = self.data_dir / "readme.txt"
        if readme.exists():
            parts.append("=== ОПИСАНИЕ ЗАДАЧИ (readme.txt) ===")
            parts.append(readme.read_text(encoding="utf-8", errors="ignore")[:4000])

        # CSV-файлы
        parts.append("\n=== ФАЙЛЫ В data/ ===")
        for fpath in sorted(self.data_dir.glob("*.csv")):
            try:
                df = pd.read_csv(fpath, nrows=3000, sep=None, engine="python")
                parts.append(f"\n--- {fpath.name} ({df.shape[0]} строк × {df.shape[1]} колонок) ---")
                for col in df.columns:
                    dtype = str(df[col].dtype)
                    null_pct = df[col].isnull().mean() * 100
                    uniq = df[col].nunique()
                    parts.append(f"  {col}: {dtype} | null={null_pct:.1f}% | nunique={uniq}")
                parts.append(f"  Пример: {df.head(1).to_dict('records')[0]}")
            except Exception as e:
                logger.warning(f"Не удалось прочитать {fpath.name}: {e}")

        # Статистика target + корреляции
        stats_parts = []
        try:
            train = pd.read_csv(self.data_dir / "train.csv", sep=None, engine="python")
            if "target" in train.columns:
                vc = train["target"].value_counts()
                balance = vc.min() / vc.max()
                stats_parts.append(
                    f"Распределение target: {vc.to_dict()} | баланс={balance:.3f}"
                )
                num_cols = [c for c in train.select_dtypes("number").columns if c != "target"]
                if num_cols:
                    corrs = (
                        train[num_cols + ["target"]]
                        .corr()["target"]
                        .drop("target")
                        .sort_values(key=abs, ascending=False)
                        .head(10)
                    )
                    stats_parts.append(f"Топ корреляций с target:\n{corrs.to_string()}")
        except Exception:
            pass

        self._stats = "\n".join(stats_parts)
        self._context = "\n".join(parts)
        return self._context

    def _detect_id_col(self) -> str:
        try:
            train = pd.read_csv(self.data_dir / "train.csv", nrows=1, sep=None, engine="python")
            return train.columns[0]
        except Exception:
            return "id"

    # ─────────────────────────────────────────────────────────────────────────
    # Deterministic fallback (без LLM)
    # ─────────────────────────────────────────────────────────────────────────

    def _run_fallback(self) -> None:
        """
        Надёжный fallback без LLM.
        Загружает все CSV, джойнит по общим ключам, создаёт базовые признаки,
        оценивает CatBoost, сохраняет топ-5.
        """
        logger.info("=== Детерминированный Fallback ===")
        try:
            train = pd.read_csv(self.data_dir / "train.csv", sep=None, engine="python")
            test = pd.read_csv(self.data_dir / "test.csv", sep=None, engine="python")

            id_col = train.columns[0]
            target_col = "target"

            train_feat = train[[id_col]].copy()
            test_feat = test[[id_col]].copy()

            # Числовые из train/test
            num_cols = [
                c for c in train.select_dtypes("number").columns
                if c not in (id_col, target_col)
            ]
            for col in num_cols[:8]:
                train_feat[col] = train[col]
                test_feat[col] = test[col]

            # Признаки из доп. таблиц
            for fpath in sorted(self.data_dir.glob("*.csv")):
                if fpath.name in ("train.csv", "test.csv"):
                    continue
                try:
                    extra = pd.read_csv(fpath, sep=None, engine="python")
                    common_keys = list(set(train.columns) & set(extra.columns) - {target_col})
                    if not common_keys:
                        continue
                    key = common_keys[0]
                    num_extra = [
                        c for c in extra.select_dtypes("number").columns
                        if c != key
                    ][:4]
                    if not num_extra:
                        continue
                    agg = extra.groupby(key)[num_extra].agg(["mean", "count"]).reset_index()
                    agg.columns = [key] + [
                        f"{c}_{stat}" for c, stat in agg.columns[1:]
                    ]
                    for new_col in agg.columns[1:]:
                        mapping = agg.set_index(key)[new_col]
                        feat_name = f"{fpath.stem}_{new_col}"[:40]
                        train_feat[feat_name] = train[key].map(mapping)
                        test_feat[feat_name] = test[key].map(mapping)
                except Exception as e:
                    logger.warning(f"Fallback: не удалось обработать {fpath.name}: {e}")

            feat_cols = [c for c in train_feat.columns if c != id_col]
            if not feat_cols:
                raise RuntimeError("Fallback не создал ни одного признака.")

            # Оценка через CatBoost
            X = train_feat[feat_cols].copy()
            y = train[target_col]

            cat_idx = [i for i, c in enumerate(feat_cols) if X[c].dtype == object]
            for c in feat_cols:
                if X[c].dtype == object:
                    X[c] = X[c].astype(str).fillna("__NA__")
                    test_feat[c] = test_feat[c].astype(str).fillna("__NA__")
                else:
                    X[c] = pd.to_numeric(X[c], errors="coerce").fillna(-999)
                    test_feat[c] = pd.to_numeric(test_feat[c], errors="coerce").fillna(-999)

            model = catboost.CatBoostClassifier(
                iterations=300,
                learning_rate=0.05,
                random_seed=42,
                verbose=0,
                cat_features=cat_idx if cat_idx else None,
            )
            model.fit(X, y)

            importance = pd.Series(
                model.get_feature_importance(), index=feat_cols
            ).sort_values(ascending=False)
            top5 = importance.head(5).index.tolist()
            logger.info(f"Fallback топ-5: {top5}")

            out_train = train[[id_col, target_col]].copy()
            out_test = test[[id_col]].copy()
            for f in top5:
                out_train[f] = train_feat[f]
                out_test[f] = test_feat[f]

            self.output_dir.mkdir(parents=True, exist_ok=True)
            out_train.to_csv(self.output_dir / "train.csv", index=False)
            out_test.to_csv(self.output_dir / "test.csv", index=False)
            logger.success(f"Fallback завершён. Признаки: {top5}")

        except Exception:
            logger.critical(f"Fallback тоже упал:\n{traceback.format_exc()}")
            # Последний резерв — сохраняем хоть что-то
            self._save_emergency_output()

    def _save_emergency_output(self) -> None:
        """Абсолютный минимум — сохраняет ID + target без признаков."""
        logger.warning("Сохраняем аварийный output (без признаков)...")
        try:
            train = pd.read_csv(self.data_dir / "train.csv", sep=None, engine="python")
            test = pd.read_csv(self.data_dir / "test.csv", sep=None, engine="python")
            id_col = train.columns[0]
            self.output_dir.mkdir(parents=True, exist_ok=True)
            train[[id_col, "target"]].to_csv(self.output_dir / "train.csv", index=False)
            test[[id_col]].to_csv(self.output_dir / "test.csv", index=False)
            logger.warning("Аварийный output сохранён (0 признаков).")
        except Exception as e:
            logger.critical(f"Аварийный output тоже провалился: {e}")
            sys.exit(1)

    # ─────────────────────────────────────────────────────────────────────────
    # Утилиты
    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_code(text: str) -> str:
        """Извлекает Python-код из markdown-блока."""
        match = re.search(r"```python\s+(.*?)\s*```", text, re.DOTALL)
        if match:
            return match.group(1).strip()
        # Fallback: убираем маркеры вручную
        cleaned = re.sub(r"```\w*", "", text).strip()
        return cleaned