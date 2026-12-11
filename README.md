# ArXiv-ML Research Assistant (RAG-система)

Локальна система генерації, доповненої пошуком (Retrieval-Augmented Generation, RAG),
призначена для семантичного пошуку та узагальнення наукових анотацій arXiv
у категорії `cs.LG` (Machine Learning) через інтерфейс командного рядка (CLI).

## Сценарій використання

- **Цільовий користувач:** магістрант або інженер-дослідник у галузі ML/SE,
  який виконує огляд сучасної наукової літератури.
- **Корпус даних:** 5 000 анотацій arXiv (`cs.LG`, 2024–2025 рр.), ліцензія CC0 1.0.
- **Очікуваний результат:** лаконічна обґрунтована відповідь із валідними цитатами
  ідентифікаторів джерел або коректна відмова за відсутності даних у корпусі.

## Технологічний стек

- **Мова програмування:** Python 3.11+
- **Векторне сховище:** ChromaDB (локальний персистентний режим)
- **Модель ембедингів:** `sentence-transformers/all-MiniLM-L6-v2` (CPU, 384-d)
- **Модель генерації:** Ollama (`llama3.2:3b`, локально)
- **Збір та підготовка даних (ЛР 2):** `requests`, `beautifulsoup4`, `PyYAML`, `matplotlib`

## Встановлення та налаштування середовища

1. Клонування репозиторію:
   ```bash
   git clone https://github.com/NureHmyrakMykhailo/rag-project-hmyrak.git
   cd rag-project-hmyrak
   ```
   або
   ```bash
   git clone https://github.com/NureKucheriavenkoKristina/rag-project-kulyk.git
   cd rag-project-kulyk
   ```

2. Створення та активація віртуального середовища Python:
   ```bash
   python -m venv .venv
   # Windows (PowerShell):
   .venv\Scripts\Activate.ps1
   # Linux / macOS:
   source .venv/bin/activate
   ```

3. Встановлення залежностей Python:
   ```bash
   pip install -r requirements.txt
   ```

4. Встановлення Ollama та завантаження локальної LLM (для ЛР 4):
   Завантажте Ollama з https://ollama.com/ та виконайте команду:
   ```bash
   ollama pull llama3.2:3b
   ```

## Запуск пайплайну збору та підготовки даних (Лабораторна робота № 2)

1. Повний запуск пайплайну (завантаження 5 000 анотацій arXiv `cs.LG`, очищення, чанкування у `data/processed/chunks.jsonl`, обчислення статистики та побудова графіків):
   ```bash
   python -m src.cli ingest
   ```
   Додаткові параметри:
   - `--limit 200` — обмежити кількість документів (зручно для швидкої демонстрації);
   - `--force-download` — примусово повторно завантажити сирі дані з arXiv API;
   - `--skip-charts` — пропустити генерацію графіків.

2. Перегляд 10 випадково відібраних документів для ручної перевірки якості очищення:
   ```bash
   python -m src.cli inspect-sample
   ```

3. Перегляд агрегованої статистики корпусу:
   ```bash
   python -m src.cli stats
   ```

4. Запуск модульних тестів пайплайну:
   ```bash
   python -m unittest discover -s tests -v
   ```

## Векторні представлення та пошук у ChromaDB (Лабораторна робота № 3)

1. Кодування всіх 7 035 чанків моделлю `all-MiniLM-L6-v2` та побудова персистентного HNSW-індексу ChromaDB (`data/chroma_db/`):
   ```bash
   python -m src.cli build-index
   ```

2. Семантичний пошук top-5 найближчих чанків за запитом із командного рядка:
   ```bash
   python -m src.cli search "How does low-rank adaptation reduce fine-tuning cost?" --top-k 5
   ```

3. Оцінювання `Recall@5`, `Recall@10`, `MRR@10` на наборі `tests/eval-set.jsonl`, проведення експериментів із параметрами HNSW та генерація графіків:
   ```bash
   python -m src.cli evaluate-index
   ```

## Гібридний пошук (BM25 + RRF) та генерація відповідей через Ollama (Лабораторна робота № 4)

1. Наскрізний запит до RAG-системи (гібридний пошук RRF `k=60` + локальна LLM `llama3.2:3b` через Ollama + валідатор цитат):
   ```bash
   python -m src.cli ask "What inference perplexity improvement does DecDEC achieve for 3-bit Llama-3-8B quantization?"
   ```
   Додаткові прапорці: `--mode hybrid|dense|bm25`, `--top-k 5`, `--json`, `--output answer.json`.

2. Порівняння ретриверів (Dense vs BM25 vs Hybrid RRF) та запуск наскрізної демонстрації на 7 запитах:
   ```bash
   python -m src.cli eval-lab4
   ```

## Структура проєкту

- `src/` — вихідний код пайплайнів прийому даних (`ingestion/`), індексування (`embeddings/`), пошуку (`retrieval/`) та CLI (`cli.py`).
- `config/settings.yaml` — YAML-конфігурація параметрів корпусу, очищення, чанкування та моделей.
- `data/processed/chunks.jsonl` — очищений та розбитий на чанки корпус у форматі JSONL.
- `reports/lab-2/data-card.md` — документація корпусу даних у форматі Data Card.
- `reports/lab-2/` — звіт з лабораторної роботи № 2 (PDF/DOCX), статистика та графіки.
- `tests/` — модульні тести (`test_ingestion.py`) та оцінювальні набори для наступних етапів.
