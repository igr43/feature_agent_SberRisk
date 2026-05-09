"""
Точка входа: python run.py
Загружает .env → проверяет данные → запускает агент.
"""

from __future__ import annotations

import sys
from pathlib import Path

from dotenv import load_dotenv
from loguru import logger


def main() -> None:
    # 1. Загрузка переменных окружения
    load_dotenv()

    # 2. Настройка логгера
    logger.remove()
    logger.add(
        sys.stdout,
        format="<green>{time:HH:mm:ss}</green> | <level>{level: <8}</level> | {message}",
        level="DEBUG",
        colorize=True,
    )

    logger.info("╔══════════════════════════════════════════╗")
    logger.info("║   AI Feature Engineering Agent v2.0     ║")
    logger.info("╚══════════════════════════════════════════╝")

    # 3. Проверка данных
    data_dir = Path("data")
    if not data_dir.exists():
        logger.error("Папка 'data/' не найдена. Положите датасеты в ./data/")
        sys.exit(1)

    for required in ("train.csv", "test.csv"):
        if not (data_dir / required).exists():
            logger.error(f"Отсутствует обязательный файл: data/{required}")
            sys.exit(1)

    # 4. Запуск агента
    from src.agent import TabularFeatureAgent

    try:
        agent = TabularFeatureAgent(data_dir="data", output_dir="output")
        agent.run()
    except Exception as e:
        logger.critical(f"Агент завершился с критической ошибкой: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()