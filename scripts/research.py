"""Исследовательский скрипт: анализ техник промптинга для определения спама в SMS.

Сравниваются четыре техники: zero-shot, CoT, few-shot, CoT + few-shot.
Для каждой техники вычисляются метрики: accuracy, precision, recall, f1.
Результаты сохраняются в research_report.md.

Датасет: SMS Spam Collection
"""

import json
import re
import requests
import pandas as pd
from pathlib import Path
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

SERVICE_URL = "http://localhost:8000/chat"
DATASET_PATH = Path("data/SMSSpamCollection.csv")
SAMPLE_SIZE = 25
RANDOM_SEED = 42

COT_PROMPT = """Ты — ассистент по определению спама в SMS-сообщениях.
Анализируй каждое сообщение пошагово:
  1. Оцени тон и срочность.
  2. Найди признаки спама: обещания призов, ссылки, финансовые предложения, давление.
  3. Сделай вывод.

Отвечай СТРОГО в формате JSON, без какого-либо дополнительного текста:
{"reasoning": "<пошаговый анализ>", "verdict": <0 или 1>}

verdict: 1 — спам, 0 — не спам."""

FEW_SHOT_PROMPT = """Ты — ассистент по определению спама в SMS-сообщениях.
Используй приведённые примеры для классификации.

Примеры:

SMS: "Win a FREE iPhone! Click here: bit.ly/abc123"
{"reasoning": "Обещание бесплатного приза и подозрительная ссылка.", "verdict": 1}

SMS: "Hey, are you coming to the party tonight?"
{"reasoning": "Обычное личное сообщение, нет признаков спама.", "verdict": 0}

SMS: "URGENT! Your account is suspended. Verify now at secure-login.ru"
{"reasoning": "Срочный язык, угроза аккаунту, подозрительный домен.", "verdict": 1}

SMS: "Can you pick up some groceries on your way home?"
{"reasoning": "Бытовая просьба, нет подозрительных элементов.", "verdict": 0}

SMS: "Congratulations! You've won $1000. Call 0800-PRIZE now!"
{"reasoning": "Обещание денежного приза и призыв позвонить — классический спам.", "verdict": 1}

SMS: "The meeting is moved to 3pm tomorrow, see you there."
{"reasoning": "Рабочее сообщение, нет признаков спама.", "verdict": 0}

Отвечай СТРОГО в формате JSON, без какого-либо дополнительного текста:
{"reasoning": "<анализ>", "verdict": <0 или 1>}

verdict: 1 — спам, 0 — не спам."""

COT_FEW_SHOT_PROMPT = """Ты — ассистент по определению спама в SMS-сообщениях.
Рассуждай пошагово, используя примеры ниже как ориентир.

Примеры:

SMS: "Win a FREE iPhone! Click here: bit.ly/abc123"
{"reasoning": "Шаг 1: 'FREE' — типичный триггер спама. Шаг 2: Укороченная ссылка — подозрительно. Шаг 3: Призыв к действию — манипуляция. Вывод: спам.", "verdict": 1}

SMS: "Hey, are you coming to the party tonight?"
{"reasoning": "Шаг 1: Личное обращение, знакомый тон. Шаг 2: Нет ссылок и призов. Шаг 3: Простой вопрос. Вывод: не спам.", "verdict": 0}

SMS: "URGENT! Your account is suspended. Verify now at secure-login.ru"
{"reasoning": "Шаг 1: URGENT создаёт давление. Шаг 2: Угроза аккаунту без контекста. Шаг 3: Домен .ru — подозрительно. Вывод: спам.", "verdict": 1}

SMS: "Can you pick up some groceries on your way home?"
{"reasoning": "Шаг 1: Личная просьба. Шаг 2: Нет финансовых мотивов. Шаг 3: Бытовой контекст. Вывод: не спам.", "verdict": 0}

Отвечай СТРОГО в формате JSON, без какого-либо дополнительного текста:
{"reasoning": "<пошаговый анализ>", "verdict": <0 или 1>}

verdict: 1 — спам, 0 — не спам."""

TECHNIQUES: dict[str, dict] = {
    "zero_shot":    {"system_prompt": "",                "structured": False},
    "cot":          {"system_prompt": COT_PROMPT,        "structured": True},
    "few_shot":     {"system_prompt": FEW_SHOT_PROMPT,   "structured": True},
    "cot_few_shot": {"system_prompt": COT_FEW_SHOT_PROMPT, "structured": True},
}


def load_dataset(path: Path, sample_size: int, seed: int) -> pd.DataFrame:
    """Загрузить и сбалансированно отсемплировать датасет SMS Spam Collection

    Args:
        path: Путь к файлу SMSSpamCollection
        sample_size: Количество сообщений на каждый класс (спам и не спам)
        seed: Зерно генератора случайных чисел для воспроизводимости

    Returns:
        DataFrame со столбцами: label, message, label_int
    """
    df = pd.read_csv(path, usecols=["v1", "v2"], encoding="latin-1").rename(columns={"v1": "label", "v2": "message"})
    df["label_int"] = (df["label"] == "spam").astype(int)

    spam = df[df["label"] == "spam"].sample(n=sample_size, random_state=seed)
    ham = df[df["label"] == "ham"].sample(n=sample_size, random_state=seed)

    result = pd.concat([spam, ham]).sample(frac=1, random_state=seed).reset_index(drop=True)
    return result


def send_request(prompt: str, system_prompt: str = "") -> str:
    """Отправить запрос на FastAPI-сервис и вернуть текст ответа

    Args:
        prompt: Пользовательский промпт
        system_prompt: Системный промпт (пустая строка — не передаётся)

    Returns:
        Текст ответа от сервиса, либо строка с ошибкой
    """
    payload = {"prompt": prompt, "system_prompt": system_prompt}
    try:
        resp = requests.post(SERVICE_URL, json=payload, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.RequestException as e:
        return f"[ERROR] {e}"


def parse_zero_shot(response: str) -> int:
    """Извлечь вердикт из свободного текста zero-shot ответа

    Ищет слово 'spam' или цифру '1'. При неоднозначности возвращает 0

    Args:
        response: Текст ответа модели

    Returns:
        1 если спам, 0 если не спам
    """
    text = response.lower()
    if re.search(r"\bspam\b", text):
        return 1
    if re.search(r"\b1\b", text):
        return 1
    return 0


def parse_json_response(response: str) -> tuple[int, str]:
    """Извлечь verdict и reasoning из JSON-ответа структурированных техник

    Пробует несколько стратегий парсинга для устойчивости к артефактам модели

    Args:
        response: Текст ответа модели, ожидаемый в формате JSON

    Returns:
        Кортеж (verdict: int, reasoning: str)
    """
    match = re.search(r'\{[^{}]*"verdict"\s*:\s*([01])[^{}]*\}', response, re.DOTALL)
    if match:
        try:
            data = json.loads(match.group(0))
            return int(data.get("verdict", 0)), data.get("reasoning", "")
        except (json.JSONDecodeError, ValueError):
            pass

    verdict_match = re.search(r'"verdict"\s*:\s*([01])', response)
    if verdict_match:
        return int(verdict_match.group(1)), ""

    return parse_zero_shot(response), ""

def run_technique(df: pd.DataFrame, technique: str, config: dict) -> list[dict]:
    """Запустить инференс одной техники промптинга на всём датасете

    Args:
        df: DataFrame с колонками message и label_int.
        technique: Название техники (zero_shot, cot, few_shot, cot_few_shot)
        config: Словарь с ключами system_prompt и structured

    Returns:
        Список словарей с полями: message, true_label, predicted, reasoning, raw_response
    """
    results = []
    system_prompt = config["system_prompt"]
    structured = config["structured"]
    total = len(df)

    for idx, row in df.iterrows():
        message = row["message"]
        true_label = row["label_int"]

        if structured:
            prompt = f"SMS: {message}"
        else:
            prompt = (
                f"Is the following SMS spam? "
                f"Reply with only 0 (not spam) or 1 (spam).\n\nSMS: {message}"
            )

        print(f"  [{idx + 1}/{total}] {technique}...")
        response = send_request(prompt, system_prompt)

        if structured:
            predicted, reasoning = parse_json_response(response)
        else:
            predicted = parse_zero_shot(response)
            reasoning = response

        results.append({
            "message": message,
            "true_label": true_label,
            "predicted": predicted,
            "reasoning": reasoning,
            "raw_response": response,
        })

    return results


def compute_metrics(results: list[dict]) -> dict:
    """Вычислить метрики качества классификации

    Args:
        results: Список словарей с ключами true_label и predicted

    Returns:
        Словарь с метриками: accuracy, precision, recall, f1
    """
    y_true = [r["true_label"] for r in results]
    y_pred = [r["predicted"] for r in results]

    return {
        "accuracy":  round(accuracy_score(y_true, y_pred), 4),
        "precision": round(precision_score(y_true, y_pred, zero_division=0), 4),
        "recall":    round(recall_score(y_true, y_pred, zero_division=0), 4),
        "f1":        round(f1_score(y_true, y_pred, zero_division=0), 4),
    }


def save_report(all_metrics: dict[str, dict], path: str = "research_report.md") -> None:
    """Сохранить отчёт перформанса всех техник в Markdown-файл

    Args:
        all_metrics: Словарь {название_техники: метрики}
        path: Путь к выходному файлу отчёта
    """
    lines = [
        "# Отчёт исследования: техники промптинга для определения спама в смс\n",
        "## Метрики качества по техникам\n",
        "| Техника | Accuracy | Precision | Recall | F1 |",
        "|---------|:--------:|:---------:|:------:|:--:|",
    ]

    for technique, m in all_metrics.items():
        lines.append(
            f"| {technique} | {m['accuracy']} | {m['precision']} | {m['recall']} | {m['f1']} |"
        )


    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nОтчёт сохранён в {path}")


if __name__ == "__main__":
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Датасет не найден: {DATASET_PATH}\n"
        )

    print("Загрузка датасета...")
    df = load_dataset(DATASET_PATH, SAMPLE_SIZE, RANDOM_SEED)
    spam_count = int(df["label_int"].sum())
    print(f"Загружено {len(df)} сообщений ({spam_count} спам, {len(df) - spam_count} не спам)\n")

    all_metrics: dict[str, dict] = {}

    for technique, config in TECHNIQUES.items():
        print(f"\n{'='*50}")
        print(f"Техника: {technique}")
        print("=" * 50)
        results = run_technique(df, technique, config)
        metrics = compute_metrics(results)
        all_metrics[technique] = metrics
        print(f"  → Метрики: {metrics}")

    print(f"\n{'='*50}")
    print("ИТОГОВЫЕ МЕТРИКИ")
    print("=" * 50)
    print(f"{'Техника':<15} {'Acc':>6} {'Prec':>6} {'Rec':>6} {'F1':>6}")
    print("-" * 45)
    for technique, m in all_metrics.items():
        print(f"{technique:<15} {m['accuracy']:>6} {m['precision']:>6} {m['recall']:>6} {m['f1']:>6}")

    save_report(all_metrics)
