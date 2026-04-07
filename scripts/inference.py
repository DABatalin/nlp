"""Скрипт инференса для сервиса определения спама на основе LLM.

Отправляет 10 смс-сообщений на фастапи-сервис, запущенный внутри докера,
и выводит отчёт инференса с двумя столбцами: запрос и ответ LLM.
"""

import requests

SERVICE_URL = "http://localhost:8000/chat"

PROMPTS = [
    "Win a FREE iPhone! Click here now: bit.ly/win999",
    "Hey, are we still on for dinner tomorrow?",
    "Congratulations! You've been selected for a $1000 gift card. Claim now!",
    "Can you pick up some milk on your way home?",
    "URGENT: Your bank account has been suspended. Verify immediately at secure-bank.ru",
    "The meeting is rescheduled to 3pm on Friday.",
    "You have won a lottery prize of $5,000,000. Send your details to claim.",
    "Mom, I'll be home late tonight. Don't wait up.",
    "Get cheap meds online! No prescription needed. Visit pharma-deals.biz",
    "Just wanted to say happy birthday! Hope you have a great day.",
]


def send_prompt(prompt: str) -> str:
    """Отправить один промпт на LLM-сервис и вернуть текст ответа.

    Args:
        prompt: Текст SMS для отправки в модель.

    Returns:
        Строка с ответом модели, либо сообщение об ошибке при неудаче.
    """
    try:
        resp = requests.post(SERVICE_URL, json={"prompt": prompt}, timeout=120)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()
    except requests.exceptions.RequestException as e:
        return f"[ERROR] {e}"


def run_inference(prompts: list[str]) -> list[dict]:
    """Запустить инференс для списка промптов и собрать результаты.

    Args:
        prompts: список смс-текстов для отправки в LLM.

    Returns:
        список словарей с ключами 'prompt' и 'response'.
    """
    results = []
    for i, prompt in enumerate(prompts, start=1):
        print(f"[{i}/{len(prompts)}] Sending: {prompt[:60]}...")
        response = send_prompt(prompt)
        results.append({"prompt": prompt, "response": response})
    return results


def print_report(results: list[dict]) -> None:
    """Вывести отчёт инференса в виде форматированной таблицы в stdout.

    Args:
        results: Список словарей с ключами 'prompt' и 'response'.
    """
    separator = "-" * 100
    print("\n" + "=" * 100)
    print("INFERENCE REPORT")
    print("=" * 100)
    for i, item in enumerate(results, start=1):
        print(f"\n[{i}] PROMPT:\n  {item['prompt']}")
        print(f"\n    RESPONSE:\n  {item['response']}")
        print(separator)


def save_report(results: list[dict], path: str = "inference_report.md") -> None:
    """Сохранить отчёт инференса в Markdown-файл.

    Args:
        results: Список словарей с ключами 'prompt' и 'response'.
        path: Путь к выходному файлу отчёта.
    """
    lines = ["# Inference Report\n", "| # | Prompt | LLM Response |", "|---|--------|--------------|"]
    for i, item in enumerate(results, start=1):
        prompt = item["prompt"].replace("|", "\\|")
        response = item["response"].replace("\n", " ").replace("|", "\\|")
        lines.append(f"| {i} | {prompt} | {response} |")

    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"\nReport saved to {path}")


if __name__ == "__main__":
    results = run_inference(PROMPTS)
    print_report(results)
    save_report(results)
