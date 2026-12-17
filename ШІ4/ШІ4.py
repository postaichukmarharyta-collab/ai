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

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ARTICLE_FILE = os.path.join(BASE_DIR, "article_llm.txt")
PROGRESS_FILE = os.path.join(BASE_DIR, "lab4_progress.json")
REPORT_FILE = os.path.join(BASE_DIR, "lab4_report.md")

SAMPLE_TEXT = (
    "Реляційні бази даних зберігають інформацію у вигляді пов'язаних таблиць і "
    "використовують мову SQL для вибірки, вставки та оновлення даних. Індекси "
    "прискорюють пошук за ключовими полями, але уповільнюють запис і оновлення, "
    "оскільки потребують підтримки актуальності індексних структур. На практиці "
    "розробники часто поєднують реляційне сховище з кешем у пам'яті, щоб "
    "зменшити затримки та навантаження на диск під час пікових читань."
)

FACT_OPINION_TEXT = (
    "PostgreSQL вийшов у 1996 році як розвиток проєкту POSTGRES у Каліфорнійському "
    "університеті в Берклі. Багато інженерів вважають його найзручнішою реляційною "
    "СУБД для складних аналітичних запитів. Підтримка типу JSONB з'явилася починаючи "
    "з версії 9.4. На мою думку, для більшості вебпроєктів PostgreSQL кращий за "
    "будь-які нереляційні бази даних."
)


def load_article_text(file_path: str) -> str:
    if os.path.exists(file_path):
        with open(file_path, "r", encoding="utf-8") as f:
            content = f.read().strip()
        if content:
            return content
    raise FileNotFoundError(
        f"Не знайдено файл великого тексту: {file_path}. "
        f"Перемістіть article_llm.txt у папку з лабораторною роботою № 4."
    )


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
    system_instruction: str | None = None,
    temperature: float = 0.7,
    top_p: float | None = None,
    response_mime_type: str | None = None,
) -> str:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model_id}:generateContent?key={API_KEY}"
    gen_config: dict = {"temperature": temperature}
    if top_p is not None:
        gen_config["topP"] = top_p
    if response_mime_type:
        gen_config["responseMimeType"] = response_mime_type

    payload: dict = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": gen_config,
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
        data = json.loads(resp.read().decode("utf-8"))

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
    top_p: float | None = None,
    response_mime_type: str | None = None,
    cache_key: str | None = None,
    progress: dict | None = None,
) -> str:
    if cache_key and progress is not None and cache_key in progress:
        return progress[cache_key]

    models = list(dict.fromkeys([PRIMARY_MODEL] + FALLBACK_MODELS))
    last_err: Exception | None = None

    for model_id in models:
        for attempt in range(1, 5):
            try:
                print(
                    f"-> [{model_id}] спроба {attempt}/4 (temp={temperature}, top_p={top_p})...",
                    flush=True,
                )
                text = call_rest_generate(
                    model_id=model_id,
                    prompt=prompt,
                    system_instruction=system_instruction,
                    temperature=temperature,
                    top_p=top_p,
                    response_mime_type=response_mime_type,
                )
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
                    time.sleep(6 * attempt)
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


def split_chunks(text: str, chunk_size: int = 1200) -> list[str]:
    return [
        text[i : i + chunk_size].strip()
        for i in range(0, len(text), chunk_size)
        if text[i : i + chunk_size].strip()
    ]


def split_sliding_window(text: str, window_size: int = 1200, overlap: int = 240) -> list[str]:
    step = max(1, window_size - overlap)
    result: list[str] = []
    for i in range(0, len(text), step):
        part = text[i : i + window_size].strip()
        if part:
            result.append(part)
        if i + window_size >= len(text):
            break
    return result


def task1_advanced_prompt(progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 1. Просунутий Prompt Engineering (генерація тестових запитань)")
    md_lines.append("## Завдання 1. Просунутий Prompt Engineering\n")

    basic_prompt = (
        f"Склади тестові запитання за наведеним текстом.\n\nТекст:\n{SAMPLE_TEXT}"
    )

    advanced_sys_role = (
        "Ти — викладач баз даних, який складає контрольні тести для студентів "
        "спеціальності «Комп'ютерні науки»."
    )
    advanced_prompt = (
        "Контекст: підготовка короткого тесту для перевірки розуміння матеріалу.\n"
        "Виконай задачу поетапно:\n"
        "1. Виділи ключові тези з тексту.\n"
        "2. Сформуй 3 тестові запитання з 4 варіантами відповіді (A, B, C, D).\n"
        "3. У кінці подай блок із правильними відповідями та коротким поясненням.\n"
        "Обмеження: обсяг до 220 слів, без вступних фраз, спиратися лише на текст.\n"
        "Формат: пронумеровані блоки.\n\n"
        f"Текст:\n{SAMPLE_TEXT}"
    )

    basic_reply = ask_gemini(
        basic_prompt,
        temperature=0.3,
        cache_key="l4_t1_quiz_basic",
        progress=progress,
    )
    adv_reply = ask_gemini(
        advanced_prompt,
        system_instruction=advanced_sys_role,
        temperature=0.3,
        cache_key="l4_t1_quiz_adv",
        progress=progress,
    )

    print(f"\n--- Варіант 1: Звичайний prompt ---\n{basic_reply}")
    print(f"\n--- Варіант 2: Просунутий prompt ---\n{adv_reply}")

    md_lines.append(
        f"### Варіант 1. Звичайний prompt\n- **Prompt:** {basic_prompt}\n\n{basic_reply}\n\n"
        f"### Варіант 2. Просунутий prompt\n- **Системна роль:** {advanced_sys_role}\n"
        f"- **Prompt:** {advanced_prompt}\n\n{adv_reply}\n"
    )


def task2_decomposition(progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 2. Декомпозиція складної задачі")
    md_lines.append("## Завдання 2. Декомпозиція складної задачі\n")

    single_prompt = (
        "На основі наведеного тексту сформуй 2 тестові запитання з 4 варіантами відповіді "
        "кожне та вкажи правильну відповідь.\n\n"
        f"Текст:\n{SAMPLE_TEXT}"
    )
    single_reply = ask_gemini(
        single_prompt,
        temperature=0.3,
        cache_key="l4_t2_single",
        progress=progress,
    )

    p_step1 = f"Етап 1. Визнач 3-4 основні поняття з тексту:\n\n{SAMPLE_TEXT}"
    concepts = ask_gemini(p_step1, temperature=0.2, cache_key="l4_t2_s1", progress=progress)

    p_step2 = (
        f"Етап 2. На основі понять:\n{concepts}\n"
        f"визнач 3 ключові факти з тексту:\n\n{SAMPLE_TEXT}"
    )
    facts = ask_gemini(p_step2, temperature=0.2, cache_key="l4_t2_s2", progress=progress)

    p_step3 = (
        f"Етап 3. На основі фактів:\n{facts}\n"
        "сформуй 2 тестові запитання, для кожного вкажи 4 варіанти відповіді (A, B, C, D) "
        "та познач правильну відповідь."
    )
    questions = ask_gemini(p_step3, temperature=0.3, cache_key="l4_t2_s3", progress=progress)

    print(f"\n--- Один запит ---\n{single_reply}")
    print(f"\n--- Етап 1: Основні поняття ---\n{concepts}")
    print(f"\n--- Етап 2: Ключові факти ---\n{facts}")
    print(f"\n--- Етап 3: Тестові запитання ---\n{questions}")

    md_lines.append(
        f"### Один загальний prompt\n- **Prompt:** {single_prompt}\n\n{single_reply}\n\n"
        f"### Послідовність prompt-запитів (декомпозиція)\n"
        f"- **Етап 1:** {p_step1}\n\n{concepts}\n\n"
        f"- **Етап 2:** {p_step2}\n\n{facts}\n\n"
        f"- **Етап 3:** {p_step3}\n\n{questions}\n"
    )


def task3_react_simulation(progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 3. Імітація ReAct")
    md_lines.append("## Завдання 3. Імітація ReAct\n")

    react_prompt = (
        "Проаналізуй текст та визнач, які твердження є фактами, а які — думками автора.\n"
        "Дотримуйся чіткої послідовності:\n"
        "1. План дій: опиши кроки аналізу тексту.\n"
        "2. Виконання та перевірка: розбери твердження з тексту та перевір кожне на факт/думку.\n"
        "3. Результат: сформуй підсумковий перелік Фактів і Думок автора.\n\n"
        f"Текст:\n{FACT_OPINION_TEXT}"
    )
    reply = ask_gemini(
        react_prompt,
        temperature=0.2,
        cache_key="l4_t3_react",
        progress=progress,
    )

    print(f"\n--- ReAct ---\n{reply}")
    md_lines.append(f"- **Prompt:** {react_prompt}\n\n{reply}\n")


def task4_structured_output(progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 4. Формування структурованого результату (JSON)")
    md_lines.append("## Завдання 4. Формування структурованого результату\n")

    json_prompt = (
        "Проаналізуй текст і поверни результат у форматі JSON за такою схемою:\n"
        "{\n"
        '  "topic": "...",\n'
        '  "key_ideas": ["...", "..."],\n'
        '  "keywords": ["...", "..."],\n'
        '  "conclusion": "..."\n'
        "}\n\n"
        f"Текст:\n{SAMPLE_TEXT}"
    )
    raw_reply = ask_gemini(
        json_prompt,
        temperature=0.1,
        response_mime_type="application/json",
        cache_key="l4_t4_json",
        progress=progress,
    )

    try:
        parsed = json.loads(raw_reply)
        formatted_json = json.dumps(parsed, ensure_ascii=False, indent=2)

        required_fields = {
            "topic": str,
            "key_ideas": list,
            "keywords": list,
            "conclusion": str,
        }
        missing = [k for k in required_fields if k not in parsed]
        wrong_types = [
            f"{k} (очікувався {t.__name__}, отримано {type(parsed[k]).__name__})"
            for k, t in required_fields.items()
            if k in parsed and not isinstance(parsed[k], t)
        ]

        if not isinstance(parsed, dict) or missing or wrong_types:
            validation_info = (
                f"Помилка структури JSON: відсутні={missing}, невідповідні типи={wrong_types}"
            )
            parsed_summary = ""
        else:
            validation_info = (
                "JSON валідний (розбір через json.loads виконано успішно, "
                "усі поля topic, key_ideas, keywords, conclusion наявні та мають коректні типи)"
            )
            parsed_summary = (
                f"- **Розібрані дані у Python:** тема — «{parsed['topic']}»; "
                f"ключових ідей — {len(parsed['key_ideas'])}; "
                f"ключові слова — {', '.join(parsed['keywords'])}.\n"
            )
    except json.JSONDecodeError as exc:
        formatted_json = raw_reply
        validation_info = f"Помилка розбору JSON: {exc}"
        parsed_summary = ""

    print(f"\n--- JSON ---\n{formatted_json}\n[{validation_info}]")
    md_lines.append(
        f"- **Prompt:** {json_prompt}\n\n```json\n{formatted_json}\n```\n\n"
        f"- **Перевірка:** {validation_info}\n{parsed_summary}"
    )

    print(f"\n--- JSON ---\n{formatted_json}\n[{validation_info}]")
    md_lines.append(
        f"- **Prompt:** {json_prompt}\n\n```json\n{formatted_json}\n```\n\n- **Перевірка:** {validation_info}\n"
    )


def task5_large_context_and_chunking(long_text: str, progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 5. Робота з великим контекстом та chunking")
    md_lines.append("## Завдання 5. Робота з великим контекстом та chunking\n")

    no_chunk_prompt = f"Зроби узагальнення наступного тексту:\n\n{long_text}"
    no_chunk_reply = ask_gemini(
        no_chunk_prompt,
        temperature=0.3,
        cache_key="l4_t5_no_chunk",
        progress=progress,
    )

    chunks = split_chunks(long_text, chunk_size=1200)
    chunk_summaries: list[str] = []
    for idx, chunk in enumerate(chunks, start=1):
        ch_prompt = f"Сформуй коротке узагальнення фрагмента {idx}:\n\n{chunk}"
        ch_reply = ask_gemini(
            ch_prompt,
            temperature=0.2,
            cache_key=f"l4_t5_chunk_{idx}",
            progress=progress,
        )
        chunk_summaries.append(f"Фрагмент {idx}: {ch_reply}")

    final_prompt = (
        "На основі узагальнень окремих фрагментів сформуй загальне узагальнення всього документа:\n\n"
        + "\n".join(chunk_summaries)
    )
    final_chunk_reply = ask_gemini(
        final_prompt,
        temperature=0.3,
        cache_key="l4_t5_final",
        progress=progress,
    )

    sw_chunks = split_sliding_window(long_text, window_size=1200, overlap=240)
    sw_summaries: list[str] = []
    for idx, sw_ch in enumerate(sw_chunks, start=1):
        sw_prompt = f"Сформуй коротке узагальнення вікна {idx}:\n\n{sw_ch}"
        sw_reply = ask_gemini(
            sw_prompt,
            temperature=0.2,
            cache_key=f"l4_t5_sw_{idx}",
            progress=progress,
        )
        sw_summaries.append(f"Вікно {idx}: {sw_reply}")

    sw_final_prompt = (
        "На основі узагальнень фрагментів зі sliding window сформуй загальне узагальнення документа:\n\n"
        + "\n".join(sw_summaries)
    )
    sw_final_reply = ask_gemini(
        sw_final_prompt,
        temperature=0.3,
        cache_key="l4_t5_sw_final",
        progress=progress,
    )

    print(f"\n--- 5.1 Без chunking ---\n{no_chunk_reply}")
    print(f"\n--- 5.2 Chunking (фрагментів: {len(chunks)}) ---")
    for item in chunk_summaries:
        print(f"\n{item}")
    print(f"\n--- Загальне узагальнення після chunking ---\n{final_chunk_reply}")
    print(f"\n--- Додатково: Sliding window (вікон: {len(sw_chunks)}) ---\n{sw_final_reply}")

    md_lines.append(
        f"### 5.1 Без chunking\n- **Джерело:** `{os.path.basename(ARTICLE_FILE)}`\n"
        f"- **Prompt:** Зроби узагальнення наступного тексту...\n\n{no_chunk_reply}\n\n"
        f"### 5.2 Chunking (фрагментів: {len(chunks)})\n"
        + "\n\n".join(chunk_summaries)
        + f"\n\n### Загальне узагальнення після chunking\n{final_chunk_reply}\n\n"
        f"### Додатково. Sliding window (вікон: {len(sw_chunks)}, overlap=240)\n"
        + "\n\n".join(sw_summaries)
        + f"\n\n### Загальне узагальнення після sliding window\n{sw_final_reply}\n"
    )


def task6_generation_params(progress: dict, md_lines: list[str]) -> None:
    print_section("ЗАВДАННЯ 6. Дослідження параметрів генерації (temperature та top-p)")
    md_lines.append("## Завдання 6. Дослідження параметрів генерації\n")

    task_prompt = "Придумай короткий слоган та опис (2-3 речення) для застосунку планування навчального часу."

    md_lines.append("### Дослідження параметра temperature\n")
    for temp in (0, 0.5, 1):
        reply = ask_gemini(
            task_prompt,
            temperature=float(temp),
            cache_key=f"l4_t6_temp_{temp}",
            progress=progress,
        )
        print(f"\n--- temperature = {temp} ---\n{reply}")
        md_lines.append(f"#### temperature = {temp}\n{reply}\n")

    md_lines.append("### Дослідження параметра top-p\n")
    for tp in (0.5, 0.8, 1.0):
        reply = ask_gemini(
            task_prompt,
            temperature=0.7,
            top_p=tp,
            cache_key=f"l4_t6_topp_{tp}",
            progress=progress,
        )
        print(f"\n--- top-p = {tp} ---\n{reply}")
        md_lines.append(f"#### top-p = {tp}\n{reply}\n")


def main() -> None:
    long_text = load_article_text(ARTICLE_FILE)
    progress = load_progress()
    md_lines = ["# Результати лабораторної роботи № 4\n"]

    task1_advanced_prompt(progress, md_lines)
    task2_decomposition(progress, md_lines)
    task3_react_simulation(progress, md_lines)
    task4_structured_output(progress, md_lines)
    task5_large_context_and_chunking(long_text, progress, md_lines)
    task6_generation_params(progress, md_lines)

    with open(REPORT_FILE, "w", encoding="utf-8") as f:
        f.write("\n".join(md_lines))
    print(f"\nГотово! Результати збережено у {REPORT_FILE}, кеш — у {PROGRESS_FILE}.")


if __name__ == "__main__":
    main()