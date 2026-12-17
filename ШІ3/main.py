import json
import os
import time
import urllib.error
import urllib.request

API_KEY = os.getenv("GEMINI_API_KEY") or "API_KEY"

PRIMARY_MODEL = "gemini-3.5-flash-lite"
FALLBACK_MODELS = [
    "gemini-3.5-flash",
]

PROGRESS_FILE = "lab_progress.json"
REPORT_FILE = "lab3_report.md"


def load_progress() -> dict:
    if os.path.exists(PROGRESS_FILE):
        try:
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            pass
    return {}


def save_progress(progress: dict) -> None:
    with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
        json.dump(progress, f, ensure_ascii=False, indent=2)


def call_rest_generate(
    model_id: str,
    prompt: str,
    system_instruction: str | None,
    temperature: float,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={API_KEY}"
    payload: dict = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": temperature},
    }
    if system_instruction:
        payload["systemInstruction"] = {"parts": [{"text": system_instruction}]}

    req = urllib.request.Request(
        url=url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    with urllib.request.urlopen(req, timeout=60) as resp:
        raw = resp.read().decode("utf-8")
        data = json.loads(raw)

    candidates = data.get("candidates") or []
    if not candidates:
        raise RuntimeError(f"Немає candidates у відповіді: {data}")
    parts = ((candidates[0].get("content") or {}).get("parts")) or []
    text = "".join(p.get("text", "") for p in parts).strip()
    if not text:
        raise RuntimeError("Порожній текст у відповіді моделі")
    return text


def ask_gemini(
    prompt: str,
    system_instruction: str | None = None,
    temperature: float = 0.7,
    cache_key: str | None = None,
    progress: dict | None = None,
) -> str:
    if cache_key and progress is not None and cache_key in progress:
        return progress[cache_key]

    models = list(dict.fromkeys([PRIMARY_MODEL] + FALLBACK_MODELS))
    last_err: Exception | None = None

    for model_id in models:
        for attempt in range(1, 5):  # до 4 спроб на кожну модель 3.5
            try:
                print(
                    f"-> [{model_id}] спроба {attempt}/4 (temp={temperature})...",
                    flush=True,
                )
                text = call_rest_generate(model_id, prompt, system_instruction, temperature)
                print("<- Отримано відповідь.", flush=True)
                time.sleep(6)

                if cache_key and progress is not None:
                    progress[cache_key] = text
                    save_progress(progress)
                return text
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", errors="replace")
                last_err = RuntimeError(f"HTTP {e.code}: {body}")
                print(
                    f"   HTTP {e.code} ({model_id}, спроба {attempt}/4): {body[:200]}",
                    flush=True,
                )
                if e.code == 429:
                    time.sleep(25 * attempt)
                elif e.code in (500, 502, 503, 504):
                    time.sleep(6 * attempt)  # 6, 12, 18, 24 сек при перевантаженні
                elif e.code == 404:
                    break
                else:
                    raise last_err
            except Exception as e:
                last_err = e
                print(
                    f"   Помилка ({model_id}, спроба {attempt}/4): {type(e).__name__}: {e}",
                    flush=True,
                )
                time.sleep(5 * attempt)

    raise RuntimeError(f"Не вдалося отримати відповідь. Остання помилка: {last_err}")


def print_section(title: str) -> None:
    print("\n" + "=" * 70)
    print(title)
    print("=" * 70)


def task1_five_queries(progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 1. Взаємодія з великою мовною моделлю")
    md_lines.append("## Завдання 1. 5 типів запитів\n")

    queries = [
        (
            "1. Пояснення",
            (
                "Поясни простими словами, що таке рекурсія у програмуванні, і наведи "
                "короткий приклад на Python (наприклад, обчислення суми чисел або "
                "факторіалу). Обов'язково вкажи базовий випадок і рекурсивний крок. "
                "Не використовуй приклад із російською матрьошкою."
            ),
        ),
        (
            "2. Генерація тексту",
            "Напиши короткий текст (4-5 речень) про те, як асинхронне програмування допомагає обробляти багато мережевих запитів у Python.",
        ),
        (
            "3. Переклад",
            (
                "Переклади наступний технічний текст українською мовою, зберігши термінологію:\n"
                "\"A hash table stores data in an associative manner using a hash function to compute an index "
                "into an array of buckets or slots, from which the desired value can be found in average O(1) time.\""
            ),
        ),
        (
            "4. Узагальнення",
            (
                "Скороти та узагальни наступний текст до 2-3 ключових тез:\n"
                "\"Git — це розподілена система контролю версій, яка дозволяє розробникам відстежувати зміни у вихідному "
                "коді під час розробки програмного забезпечення. Вона дає змогу створювати гілки для паралельної роботи "
                "над новими функціями чи виправленням помилок, об'єднувати зміни (merge або rebase), повертатися до "
                "попередніх станів проєкту та ефективно співпрацювати у команді через віддалені репозиторії.\""
            ),
        ),
        (
            "5. Генерація списку",
            "Сформуй список з 5 структур даних у програмуванні. Для кожного елемента вкажи: назву, основне призначення та складність пошуку в середньому випадку.",
        ),
    ]

    for idx, (q_type, prompt) in enumerate(queries):
        reply_key = f"t1_reply_v2_{idx}" if idx == 0 else f"t1_reply_{idx}"
        reply = ask_gemini(prompt, cache_key=reply_key, progress=progress)

        print(f"\n--- {q_type} ---\n{reply}")
        md_lines.append(
            f"### {q_type}\n- **Prompt:** {prompt}\n- **Відповідь:**\n\n{reply}\n"
        )


def task2_zero_vs_few_shot(progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 2. Zero-shot vs Few-shot prompting")
    md_lines.append("## Завдання 2. Zero-shot vs Few-shot\n")

    target_review = "Нова версія працює стабільно, але документація до асинхронних методів місцями застаріла."
    zero_shot_prompt = (
        f"Визнач настрій та основну технічну тему відгуку користувача про бібліотеку:\n\"{target_review}\""
    )
    few_shot_prompt = (
        "Визнач настрій, основну технічну тему та короткий висновок для відгуку користувача про бібліотеку.\n"
        "Дотримуйся суворо такого формату:\n"
        "Настрій: <Позитивний / Нейтральний / Негативний / Змішаний>\n"
        "Тема: <коротка технічна тема>\n"
        "Висновок: <одне речення>\n\n"
        "Приклад 1:\n"
        "Відгук: \"Бібліотека встановлюється швидко, але при великих датасетах споживає забагато пам'яті.\"\n"
        "Настрій: Змішаний\n"
        "Тема: Продуктивність і споживання пам'яті\n"
        "Висновок: Інструмент зручний у старті, але потребує оптимізації роботи з пам'яттю.\n\n"
        "Приклад 2:\n"
        "Відгук: \"Після оновлення зламалася сумісність зі старими конфігураціями.\"\n"
        "Настрій: Негативний\n"
        "Тема: Зворотна сумісність\n"
        "Висновок: Оновлення спричинило регресію зі старими конфігураціями.\n\n"
        "Приклад 3:\n"
        "Відгук: \"Зручний інтерфейс клієнта та зрозумілі приклади запитів для базових сценаріїв.\"\n"
        "Настрій: Позитивний\n"
        "Тема: Зручність API та приклади використання\n"
        "Висновок: Бібліотека добре підходить для швидкого впровадження стандартних задач.\n\n"
        f"Відгук: \"{target_review}\""
    )

    zero_reply = ask_gemini(
        zero_shot_prompt,
        temperature=0.2,
        cache_key="t2_zero_reply",
        progress=progress,
    )
    few_reply = ask_gemini(
        few_shot_prompt,
        temperature=0.2,
        cache_key="t2_few_reply_v2",
        progress=progress,
    )
    print(f"\n[Zero-shot]\n{zero_reply}\n\n[Few-shot]\n{few_reply}")
    md_lines.append(
        f"- **Zero-shot prompt:** {zero_shot_prompt}\n\n{zero_reply}\n\n- **Few-shot prompt:** {few_shot_prompt}\n\n{few_reply}\n"
    )


def task3_prompt_improvement(progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 3. Удосконалення prompt")
    md_lines.append("## Завдання 3. Удосконалення prompt\n")

    bad_prompt = "Розкажи про штучний інтелект."
    good_prompt = (
        "Ти — технічний редактор і фахівець із машинного навчання. "
        "Поясни студентам спеціальності «Комп'ютерні науки», як працюють сучасні моделі "
        "штучного інтелекту на базі машинного навчання (на прикладі обробки тексту). "
        "Структура: 1) Принцип роботи, 2) Навчання та інференс, 3) Застосування і обмеження. "
        "Обсяг — до 180 слів, стиль — чіткий та технічно коректний."
    )

    bad_reply = ask_gemini(bad_prompt, cache_key="t3_bad_reply", progress=progress)
    good_reply = ask_gemini(good_prompt, cache_key="t3_good_reply", progress=progress)
    print(f"\n[Початковий]\n{bad_reply}\n\n[Вдосконалений]\n{good_reply}")
    md_lines.append(
        f"- **Початковий prompt:** {bad_prompt}\n\n{bad_reply}\n\n- **Вдосконалений prompt:** {good_prompt}\n\n{good_reply}\n"
    )


def task4_system_roles(progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 4. Використання системної ролі")
    md_lines.append("## Завдання 4. Системні ролі\n")

    prompt = "Поясни, що таке кешування та навіщо воно потрібне."
    roles = {
        "Викладач": "Ти — викладач університету. Пояснюй просто, послідовно та з наочними прикладами.",
        "Програміст": "Ти — senior software engineer. Пояснюй практично з фокусом на архітектуру, TTL, LRU та інвалідацію кешу.",
        "Науковець": "Ти — науковець у галузі комп'ютерних наук. Пояснюй академічно, згадуючи локальність звернень та ієрархію пам'яті.",
    }

    for role_name, sys_instr in roles.items():
        reply = ask_gemini(
            prompt,
            system_instruction=sys_instr,
            cache_key=f"t4_role_{role_name}",
            progress=progress,
        )
        print(f"\n--- Роль: {role_name} ---\n{reply}")
        md_lines.append(
            f"### Роль: {role_name}\n- **Системна інструкція:** {sys_instr}\n- **Prompt:** {prompt}\n\n{reply}\n"
        )


def main() -> None:
    progress = load_progress()
    md_lines = ["# Результати лабораторної роботи № 3\n"]
    task1_five_queries(progress, md_lines)
    task2_zero_vs_few_shot(progress, md_lines)
    task3_prompt_improvement(progress, md_lines)
    task4_system_roles(progress, md_lines)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"\nГотово! Звіт збережено у {REPORT_FILE}, кеш — у {PROGRESS_FILE}.")


if __name__ == "__main__":
    main()