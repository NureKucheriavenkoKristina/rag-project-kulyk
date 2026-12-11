**Міністерство освіти і науки України**  
**Харківський національний університет радіоелектроніки**  
**Кафедра програмної інженерії**

# ЗВІТ
**з лабораторної роботи № 4**  
з дисципліни «Технології розробки гібридних систем штучного інтелекту»  
на тему: **«Розроблення RAG-системи. Алгоритми пошуку»**

| Виконали: | Перевірив: |
| :--- | :--- |
| ст. гр. ІПЗм-26-2<br>Гмирак М. Д.<br>Кулик К. Р. | Асистент кафедри ПІ<br>Дашенков Д. С. |

**Харків 2026**

---

## 1 МЕТА ТА ПОСТАНОВКА ЗАВДАННЯ

Метою лабораторної роботи № 4 є розроблення повноцінної наскрізної (end-to-end) RAG-системи «ArXiv-ML Research Assistant», що об’єднує щільний векторний пошук (ChromaDB із лабораторної роботи № 3) і розріджений лексичний пошук BM25 через алгоритм Reciprocal Rank Fusion (RRF), інтегрує етап генерації відповіді на базі локальної великої мовної моделі (Ollama, `llama3.2:3b`) та забезпечує детермінований інтерфейсний контракт перевірки цитування джерел.

У межах лабораторної роботи формуються навички побудови гібридних систем інформаційного пошуку, оркестрації локального інференсу LLM, проєктування контрактів надійності між генеративною моделлю та прикладним кодом, а також критичного аналізу поведінки RAG-систем на реальних наукових запитах. Відповідно до методичних вказівок необхідно виконати шість послідовних завдань:

* **Завдання 1:** реалізувати функцію щільного пошуку поверх персистентного векторного індексу ChromaDB з лабораторної роботи № 3 (`src/retrieval/dense.py`);
* **Завдання 2:** реалізувати розріджений лексичний пошук BM25 (`rank_bm25`) над тим самим корпусом із 7 035 чанків (`src/retrieval/bm25.py`) і порівняти видачу Dense та BM25 на 5 прикладах запитів (точні терміни проти переформулювань);
* **Завдання 3:** реалізувати гібридний пошук методом Reciprocal Rank Fusion (RRF) зі стандартною константою $k = 60$, об’єднавши результати щільного та розрідженого ретриверів (`src/retrieval/hybrid.py`);
* **Завдання 4:** реалізувати етап генерації (`src/retrieval/generator.py`): сформувати промпт із top-5 знайдених чанків, інтегрувати локальну LLM через Ollama (`llama3.2:3b`) та інструктувати модель цитувати номери джерел і повідомляти про недостатність контексту;
* **Завдання 5:** реалізувати інтерфейсний контракт і валідатор (`src/retrieval/validator.py`, `src/retrieval/rag_pipeline.py`): парсинг процитованих ідентифікаторів, перевірку їхньої належності до поточного списку знайдених чанків і визначену поведінку при порушенні (1 повторний запит із поясненням помилки та безпечний `UNCERTAIN_RESPONSE` у разі повторної невдачі);
* **Завдання 6:** зібрати єдиний CLI-скрипт (`python -m src.cli ask "<запит>"`), продемонструвати наскрізну роботу RAG-системи на 7 запитах різного типу та проаналізувати сильні й слабкі сторони реалізації.

---

## 2 СТИСЛІ ТЕОРЕТИЧНІ ВІДОМОСТІ

У сучасних системах Retrieval-Augmented Generation (RAG; Lewis et al., 2020) якість фінальної відповіді визначається як повнотою та точністю пошукового етапу (retrieval), так і дотриманням обмежень фактологічної обґрунтованості на етапі генерації (grounding). Поєднання двох принципово різних парадигм пошуку — щільного векторного та розрідженого лексичного — усуває індивідуальні слабкості кожного підходу.

Щільний пошук (Dense Retrieval) кодує запит і документи в щільні семантичні вектори простору $\mathbb{R}^{384}$ (`all-MiniLM-L6-v2`) і ранжує їх за косинусною подібністю. Він ефективно знаходить перефразовані формулювання та синоніми, проте може занижувати ранг документів із рідкісними акронімами, номерами моделей або числовими специфікаціями (наприклад, «DecDEC», «3-bit», «SVH-PSL», «RTX 4050»). Натомість імовірнісний алгоритм Okapi BM25 (Robertson & Zaragoza, 2009) обчислює лексичну релевантність документа $D$ до запиту $Q = \{q_1, \dots, q_n\}$ за формулою:

$$\text{BM25}(D, Q) = \sum_{i=1}^{n} \text{IDF}(q_i) \cdot \frac{f(q_i, D) \cdot (k_1 + 1)}{f(q_i, D) + k_1 \cdot \left(1 - b + b \cdot \frac{|D|}{\text{avgdl}}\right)} \quad (1)$$

де $f(q_i, D)$ — частота терміна $q_i$ у документі $D$; $|D|$ та $\text{avgdl}$ — довжина документа й середня довжина документа в корпусі; $\text{IDF}(q_i)$ — обернена документна частота; стандартні параметри в `BM25Okapi` становлять $k_1 = 1{,}5$ і $b = 0{,}75$. BM25 забезпечує точний збіг рідкісних технічних термінів, але страждає від лексичного розриву (vocabulary mismatch) при синонімічних запитах.

Оскільки оцінки косинусної подібності ($[0; 1]$) та BM25 ($[0; +\infty)$) мають несумісні шкали й нелінійні розподіли, їхнє пряме лінійне зважування потребує чутливого калібрування. Надійнішим підходом є безпараметричне злиття за рангами — Reciprocal Rank Fusion (RRF; Cormack et al., 2009), яке агрегує позиції документа $d$ у кожному списку $r \in R$:

$$\text{RRF}(d) = \sum_{r \in R} \frac{1}{k + \text{rank}_r(d)}, \quad k = 60 \quad (2)$$

Константа згладжування $k = 60$ запобігає надмірному домінуванню першої позиції одного ретривера та віддає перевагу документам, які стабільно високо оцінені обома алгоритмами (консенсусне підсилення). Завершальним архітектурним шаром є детермінований інтерфейсний контракт RAG: перевірка формату відповіді LLM, валідація належності кожного процитованого ідентифікатора до множини реально переданих у промпт чанків та визначений механізм відновлення (retry) або безпечної відмови (fallback), що унеможливлює появу вигаданих посилань у відповіді користувачеві.

---

## 3 ХІД ВИКОНАННЯ РОБОТИ ТА ОПИС РЕАЛІЗОВАНИХ КОМПОНЕНТІВ

### 3.1 Архітектура модуля пошуку та реалізація BM25 і RRF

Для виконання завдань 1–3 створено пакет `src/retrieval/` із трьома узгодженими компонентами пошуку над корпусом 7 035 чанків (`data/processed/chunks.jsonl` та ChromaDB `data/chroma_db/` з ЛР 3):

* **Щільний пошук (`src/retrieval/dense.py`):** функціональна обгортка `dense_search(query, top_k=5)` поверх класу `DenseRetriever` із ЛР 3 (ChromaDB 1.5.9, `all-MiniLM-L6-v2`, L2-нормалізовані 384-вимірні вектори, HNSW cosine). Повертає уніфіковані записи з полями `rank`, `chunk_id`, `doc_id`, `title`, `url`, `text`, `score` і `method = "dense"`;
* **Розріджений пошук BM25 (`src/retrieval/bm25.py`):** реалізовано спеціалізований токенізатор наукових ML-текстів `tokenize_for_bm25()` та клас `BM25Retriever` поверх `rank_bm25.BM25Okapi`. На відміну від наївного поділу за пробілами, токенізатор зберігає складені технічні ідентифікатори (наприклад, «llama-3-8b», «3-bit», «svh-psl», «cs.lg») як цілісні токени й одночасно додає їхні алфавітно-цифрові компоненти довжиною від 2 символів. Сортування результатів виконується стабільно (`kind="stable"`) для повної відтворюваності;
* **Гібридний пошук RRF (`src/retrieval/hybrid.py`):** функція `reciprocal_rank_fusion(ranked_lists, k=60, top_k=5)` та клас `HybridRetriever`. Для кожного запиту обидва базові ретривери формують розширений пул із `candidate_k = 25` кандидатів, після чого RRF об’єднує списки за формулою (2), зберігаючи в метаданих результату поля `rrf_score`, `dense_rank` і `bm25_rank` для прозорого аналізу внеску кожного алгоритму.

**Лістинг 1 – Ключові фрагменти токенізації BM25 та гібридного злиття RRF $k = 60$ (`src/retrieval/bm25.py`, `src/retrieval/hybrid.py`)**

```python
def tokenize_for_bm25(text: str) -> list[str]:
    tokens: list[str] = []
    for match in _TOKEN_RE.finditer(text.lower()):
        tok = match.group(0)
        tokens.append(tok)
        if "-" in tok or ":" in tok or "/" in tok:
            raw_parts = re.split(r"[-:/]", tok)
            if len(raw_parts) > 1:
                tokens.extend(p for p in raw_parts if len(p) >= 2)
    return tokens


def reciprocal_rank_fusion(ranked_lists, k: int = 60, top_k: int = 5):
    fused_scores, chunk_records, rank_details = {}, {}, {}
    for result_list in ranked_lists:
        for pos, item in enumerate(result_list, start=1):
            cid = item["chunk_id"]
            rank_val = int(item.get("rank", pos))
            fused_scores[cid] = fused_scores.get(cid, 0.0) + 1.0 / (k + rank_val)
            chunk_records.setdefault(cid, item)
            method = str(item.get("method", "unknown"))
            rank_details.setdefault(cid, {})[f"{method}_rank"] = rank_val
    sorted_ids = sorted(fused_scores, key=lambda c: (-fused_scores[c], c))[:top_k]
    return [{**chunk_records[c], "rrf_score": round(fused_scores[c], 6)} for c in sorted_ids]
```

### 3.2 Локальна генерація через Ollama та інтерфейсний контракт

Для виконання Завдання 4 на робочій станції розгорнуто локальний сервер Ollama 0.40.21 (`http://127.0.0.1:11434`) із прискоренням на графічному процесорі NVIDIA RTX 4050 Laptop GPU та завантажено компактну інструктивну модель Meta Llama 3.2 — `llama3.2:3b` (обсяг ваг 2,0 ГБ). У модулі `src/retrieval/generator.py` реалізовано клас `OllamaGenerator`, що використовує офіційний клієнт `ollama.Client` із параметрами `temperature = 0,1` і `num_predict = 400`. У системному промпті моделі задано чотири жорсткі правила: (1) використовувати виключно надані пронумеровані уривки `[1]..[5]`; (2) після кожного фактичного твердження вказувати номер джерела у квадратних дужках (`[1]`, `[2]`); (3) ніколи не вигадувати неіснуючих індексів; (4) якщо наданий контекст не містить відповіді на запит, явно повернути рядок із маркером `INSUFFICIENT_CONTEXT`.

Для виконання Завдання 5 у модулях `src/retrieval/validator.py` і `src/retrieval/rag_pipeline.py` реалізовано детермінований інтерфейсний контракт. Функція `parse_citations()` витягує з тексту відповіді всі числові посилання (`[1]`, `[1, 3]`, `[Source 2]`) та прямі ідентифікатори чанків (`[arXiv:XXXX.XXXXX#chunk_Y]`) і перевіряє, чи належить кожен із них до множини поточних знайдених чанків ($1 \le i \le K$). Функція `validate_contract()` класифікує відповідь на три стани: `answered` (валідна змістовна відповідь із принаймні одним перевіреним цитуванням і нулем невалідних посилань), `abstained` (явна відмова через брак контексту) та `invalid` (порожня відповідь, вигадане посилання або змістовна відповідь без жодного цитування).

У разі порушення контракту оркестратор `RAGPipeline.answer()` виконує рівно один автоматичний повторний запит (`max_retries = 1`), додаючи до діалогу попередню відповідь моделі та конкретну причину відхилення від валідатора. Якщо й друга спроба не проходить перевірку, система гарантовано не повертає неперевірений текст моделі, а формує детерміновану відповідь зі статусом `uncertain` (префікс `UNCERTAIN_RESPONSE`) та списком релевантних ідентифікаторів чанків для безпосередньої перевірки користувачем.

**Лістинг 2 – Логіка детермінованого валідатора інтерфейсного контракту (`src/retrieval/validator.py`)**

```python
def validate_contract(response_text: str, retrieved_chunks: list[dict],
                      require_citation: bool = True) -> ValidationResult:
    cleaned = response_text.strip()
    if not cleaned:
        return ValidationResult(False, "invalid", [], [], [], "Empty model response.")
    valid_idx, valid_cids, invalid_cits = parse_citations(cleaned, retrieved_chunks)
    if invalid_cits:
        return ValidationResult(False, "invalid", valid_idx, valid_cids, invalid_cits,
            f"Response cites identifier(s) not in retrieved chunks: {', '.join(invalid_cits)}.")
    if detect_abstention(cleaned):
        return ValidationResult(True, "abstained", valid_idx, valid_cids, [],
            "Model properly abstained due to insufficient context.")
    if require_citation and not valid_cids:
        return ValidationResult(False, "invalid", [], [], [],
            "Substantive answer contains no valid source citations.")
    return ValidationResult(True, "answered", valid_idx, valid_cids, [],
        f"Contract satisfied with {len(valid_cids)} valid source citation(s).")
```

### 3.3 Єдиний CLI-інтерфейс та модульне тестування

У файлі `src/cli.py` оновлено підкоманду `search` (додано вибір режиму `--mode dense|bm25|hybrid`), реалізовано єдину команду наскрізного RAG-запиту `python -m src.cli ask "<запит>" [--top-k 5] [--mode hybrid] [--json] [--output FILE]` та команду комплексного бенчмаркінгу `eval-lab4` (модуль `src/retrieval/benchmark.py`). Параметри пошуку (`rrf_k = 60`, `candidate_k = 25`) та генерації (`llama3.2:3b`, `temperature = 0,1`, `max_retries = 1`) централізовано в `config/settings.yaml` (версія `0.4.0-lab4`). У файлі `tests/test_retrieval.py` додано 7 нових модульних тестів, що перевіряють токенізатор BM25, ранжування BM25Okapi, формулу RRF, розпізнавання валідних/вигаданих/відсутніх цитат, виявлення відмови, відновлення після retry та перехід в `UNCERTAIN_RESPONSE` при подвійному порушенні. Усі 17 модульних тестів проєкту (ЛР 2 + ЛР 3 + ЛР 4) успішно пройдені.

---

## 4 РЕЗУЛЬТАТИ РОБОТИ

### 4.1 Кількісне порівняння Dense, BM25 та Hybrid RRF

Оцінювання всіх трьох пошукових алгоритмів виконано на оцінювальному наборі `tests/eval-set.jsonl` (20 запитів, сформованих у ЛР 3) у «теплому» режимі після ініціалізації індексів. Зведені показники якості та затримки наведено в таблиці 1 та візуалізовано на рисунку 1.

**Таблиця 1 – Кількісне порівняння алгоритмів пошуку на `tests/eval-set.jsonl` (20 запитів)**

| Алгоритм пошуку | R@1 | R@5 | R@10 | MRR@10 | Doc R@1 | Сер. час (мс) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Dense (ChromaDB `all-MiniLM-L6-v2`) | 95,0 % | 100,0 % | 100,0 % | 0,9750 | 100,0 % | 38,67 |
| Sparse BM25 (`rank_bm25`, `BM25Okapi`) | 100,0 % | 100,0 % | 100,0 % | 1,0000 | 100,0 % | 68,52 |
| Hybrid RRF ($k = 60$, пул 25) | 100,0 % | 100,0 % | 100,0 % | 1,0000 | 100,0 % | 120,22 |

Результати таблиці 1 свідчать, що як BM25, так і гібридний пошук RRF усунули єдину помилку щільного ретривера на рівні першої позиції (запит `q10` щодо NetFlowGen, де Dense ставив `chunk_1` вище за `chunk_0`), підвищивши Chunk Recall@1 із 95,0 % до 100,0 % та MRR@10 із 0,9750 до 1,0000. Гібридний пошук очікувано має вищу затримку (120,22 мс у середньому проти 38,67 мс у Dense і 68,52 мс у BM25), оскільки послідовно викликає обидва ретривери з розширеним пулом кандидатів (top-25), однак ця затримка становить менше 5 % від загального часу генерації відповіді LLM (~2,45 с).

![Порівняння якості та середньої затримки алгоритмів Dense, BM25 та Hybrid RRF](reports/lab-4/figures/fig1_retrieval_comparison.png)  
*Рисунок 1 – Порівняння якості (Recall@1, Recall@5, MRR@10) та середньої затримки алгоритмів Dense, BM25 та Hybrid RRF ($k = 60$)*

### 4.2 Якісне порівняння Dense, BM25 та Hybrid RRF на 5 прикладах запитів

Оскільки базовий оцінювальний набір `tests/eval-set.jsonl` дає високий recall для всіх методів, відповідно до Завдання 2 додатково проведено детальне якісне порівняння на 5 контрастних запитах: трьох запитах із точними технічними термінами й акронімами (`c1`–`c3`) і двох перефразованих запитах без згадування назв методів (`c4`–`c5`). Зведені результати top-3 видачі наведено в таблиці 2.

**Таблиця 2 – Порівняння видачі Dense, BM25 та Hybrid RRF ($k = 60$) на 5 прикладах запитів**

| ID / тип | Запит користувача | Dense (Top-3) | BM25 (Top-3) | Hybrid RRF (Top-3) |
| :--- | :--- | :--- | :--- | :--- |
| `c1` (точні терміни) | DecDEC 3-bit Llama-3-8B-Instruct perplexity RTX 4050 | 1. DecDEC#1 (0,52)<br>2. MixLLM#1 (0,51)<br>3. QGEC Quantum (0,38 — шум) | 1. DecDEC#1 (94,7)<br>2. DecDEC#0 (56,7)<br>3. Basque LLM (20,5 — шум) | 1. DecDEC#1 (D:1, B:1)<br>2. DecDEC#0 (D:10, B:2)<br>3. CodeGEMM#0 (D:5, B:8) |
| `c2` (точні терміни) | NetFlowGen DDoS attack detection NetFlow records | 1. NetFlowGen#0 (0,59)<br>2. NetFlowGen#1 (0,59)<br>3. MIETT Traffic (0,53) | 1. NetFlowGen#0 (35,3)<br>2. DDoS flooding (21,8)<br>3. NetFlowGen#1 (20,4) | 1. NetFlowGen#0 (D:1, B:1)<br>2. NetFlowGen#1 (D:2, B:3)<br>3. DDoS flooding (D:4, B:2) |
| `c3` (точні терміни) | SVH-PSL Stein Variational Gradient Descent Hypernetworks Pareto | 1. SVH-PSL#0 (0,68)<br>2. HyperNet Fields (0,54)<br>3. SVH-PSL#1 (0,51) | 1. SVH-PSL#0 (55,6)<br>2. SVH-PSL#1 (39,6)<br>3. Condensed SVGD (31,6) | 1. SVH-PSL#0 (D:1, B:1)<br>2. SVH-PSL#1 (D:3, B:2)<br>3. HyperNet Fields (D:2, B:5) |
| `c4` (перефраз) | How can small adapter weights lower GPU memory when specializing huge neural networks? | 1. FastCHGNet#1 (0,53)<br>2. HaShiFlex#1 (0,46)<br>3. DEX Tiny AI (0,45) | 1. AdaGradSelect (16,4)<br>2. OP-LoRA#0 (15,8)<br>3. Tiny Recursive (15,4) | 1. FastCHGNet#1 (D:1, B:25)<br>2. Lillama#0 (D:19, B:9)<br>3. AdaGradSelect / 4. OP-LoRA |
| `c5` (перефраз) | How can we prove that a graph model truly erased private user records after deletion? | 1. Forget&Explain (0,47)<br>2. AL-GNN Privacy (0,42)<br>3. Selective Forgetting | 1. Forget&Explain (27,0)<br>2. Random Walks (26,0)<br>3. MobileFineTuner (25,4) | 1. Forget&Explain (D:1, B:1)<br>2. Private MST (D:5, B:10)<br>4. AL-GNN Privacy (D:2) |

Аналіз таблиці 2 наочно демонструє комплементарність алгоритмів і перевагу RRF. На запиті з точними технічними термінами `c1` (DecDEC, 3-bit, Llama-3-8B-Instruct) Dense опустив другий релевантний фрагмент `DecDEC#chunk_0` аж на 10-ту позицію та підняв у top-3 нерелевантну статтю про квантові коди (QGEC); натомість BM25 поставив обидва чанки DecDEC на позиції #1–#2, але додав шум на позиції #3 (Basque LLM через слово «Instruct»). Гібридний RRF об’єднав переваги обох підходів: у top-3 опинилися виключно профільні статті з низькобітного квантування LLM (DecDEC#1, DecDEC#0, CodeGEMM#0). Навпаки, на перефразованому запиті `c5` (без слів «unlearning» і «GDPR») щільний пошук упевнено знайшов три статті з приватності та забування (Forget & Explain, AL-GNN, Selective Forgetting), тоді як BM25 збився на випадковий збіг слів «graph» і «model» (Random Walks, MobileFineTuner); RRF зберіг еталонну статтю на першому місці й повернув AL-GNN у top-4.

### 4.3 Демонстрація наскрізної роботи RAG-системи на 7 запитах

Роботу повного наскрізного пайплайна (гібридний пошук RRF top-5 → промпт → локальна LLM `llama3.2:3b` → перевірка контракту цитування з retry/fallback) перевірено на 7 запитах різної складності: точна числова метрика (`rag_1`), перефраз концепції (`rag_2`), огляд методу (`rag_3`), прикладна наукова задача (`rag_4`), короткий факт (`rag_5`), синтез кількох статей (`rag_6`) та негативний позадоменний запит для перевірки механізму відмови (`rag_7`). У лістингу 3 наведено реальний консольний вивід єдиного CLI для запиту `rag_1`, де наочно спрацював механізм автоматичного повторного запиту (спроб: 2).

**Лістинг 3 – Реальний консольний вивід єдиної CLI-команди `ask` на запиті `rag_1`**

```text
$ python -m src.cli ask "What inference perplexity improvement does DecDEC \
    achieve for 3-bit Llama-3-8B quantization?" --top-k 5
========================================================================================
Запит: What inference perplexity improvement does DecDEC achieve for 3-bit Llama-3-8B quantization?
Режим пошуку: hybrid | Модель LLM: llama3.2:3b | Статус: answered | Контракт: OK (спроб: 2)
Затримка: retrieval=93.0 мс, generation=1765.9 мс, total=1858.9 мс
----------------------------------------------------------------------------------------
Відповідь:
DecDEC reduces the perplexity of a 3-bit Llama-3-8B-Instruct model from 10.15 to 9.12 --
outperforming its 3.5-bit counterpart -- as stated in [1].

Процитовані джерела (перевірено контрактом):
  [1] arXiv:2412.20185#chunk_1 — DecDEC: A Systems Approach to Advancing Low-Bit LLM Quantization
      https://arxiv.org/abs/2412.20185
========================================================================================
```

**Таблиця 3 – Зведені результати наскрізного тестування RAG-системи на 7 запитах (`llama3.2:3b`, теплий прогін)**

| ID | Запит | Статус | Спроб | Процитовані джерела | Час (мс) | Перевірка відповіді |
| :--- | :--- | :---: | :---: | :--- | :---: | :--- |
| `rag_1` | Perplexity DecDEC для 3-bit Llama-3-8B | `answered` (OK) | 2 | `arXiv:2412.20185#chunk_1` | 1 858,8 | Точно: perplexity 10,15 → 9,12 (краще за 3,5-біт). Спроба 1 без цитати → retry додав `[1]`. |
| `rag_2` | Верифікація GNN unlearning під GDPR | `answered` (OK) | 1 | `arXiv:2512.07450#chunk_0` | 4 093,8 | Точно перелічено всі 5 метрик пояснюваності (residual attribution, heatmap shift, score dev., GED, rule shift). |
| `rag_3` | Гіперграфова пам’ять HGMEM у RAG | `answered` (OK) | 1 | `arXiv:2512.23959#chunk_0` | 1 965,9 | Точно описано гіперграфову робочу пам’ять і взаємодії вищого порядку для multi-step RAG. |
| `rag_4` | Оцінка UQ у Hybrid Physics + GPR (FO) | `answered` (OK) | 1 | `arXiv:2512.10457#chunk_0` | 2 016,5 | Точно: епістемічна невизначеність (posterior variance GPR) + алеаторна (Delta method). |
| `rag_5` | Вплив prompt repetition на якість і latency | `answered` (OK) | 1 | `arXiv:2512.14982#chunk_0` | 2 243,1 | Абзац 1 точно цитує `[1]` (якість ↑ без зростання latency), але в абзаці 2 модель самосуперечить. |
| `rag_6` | Методи проти catastrophic forgetting у LoRA | `answered` (OK) | 1 | `[1..5]` (5 статей: 2512.17720, 2512.22337, 2512.15634, 2512.23017, 2412.08946) | 4 510,8 | Повний багатодокументний синтез 5 статей: LaLoRA `[1]`, Replay `[2]`, Rank Trade-offs `[3]`, Merge before Forget `[4]`, MoSLD `[5]`. |
| `rag_7` | Рецепт фісташкового морозива (негативний) | `uncertain` (fallback) | 2 | — (fallback) | 491,4 | Позадоменний запит: на обох спробах без маркера й цитат → контракт заблокував текст і видав `UNCERTAIN_RESPONSE`. |

У теплому режимі на GPU NVIDIA RTX 4050 середня затримка гібридного пошуку склала 102,55 мс (4,2 % загального часу), середня затримка генерації LLM — 2 351,77 мс (95,8 %), середній загальний час на запит — 2 454,31 мс (від 0,49 с до 4,51 с). Частка прямого виконання контракту становила 85,7 % (6 із 7 запитів), а на 7-му позадоменному запиті контракт коректно застосував безпечний fallback `UNCERTAIN_RESPONSE`. Жодної галюцинованої цитати (`invalid_citations = []`) не зафіксовано на жодному з 7 запитів. Деталізацію затримок і кількості джерел подано на рисунку 2.

![Розподіл затримок, статусів контракту та кількості процитованих джерел на 7 демонстраційних запитах RAG](reports/lab-4/figures/fig2_rag_e2e.png)  
*Рисунок 2 – Розподіл затримок (пошук vs генерація), статусів контракту та кількості процитованих джерел на 7 демонстраційних запитах RAG*

**Лістинг 4 – Фрагменти реальних відповідей RAG-системи: синтез 5 джерел (`rag_6`) та спрацьовування контракту fallback (`rag_7`)**

```text
[rag_6 — багатодокументний синтез 5 статей, 1 спроба, 4 510,8 мс]
The methods in the corpus that address parameter-efficient fine-tuning or catastrophic
forgetting in LoRA are:
* LaLoRA [1], which applies a Laplace approximation to Low-Rank Adaptation to constrain
  updates in high-curvature directions and preserve prior knowledge.
* The Effectiveness of Approximate Regularized Replay ... [2], which demonstrates that
  small tweaks to the training procedure can virtually eliminate catastrophic forgetting.
* Exploring LoRA Rank Trade-offs ... [3], comparing SFT and PEFT/LoRA across reasoning tasks.
* Merge before Forget [4], which orthogonally initializes and sequentially merges LoRA updates.
* MoSLD [5], a mixture-of-shared-LoRAs model with a dropout strategy.

[rag_7 — негативний позадоменний запит, 2 спроби, 491,4 мс, безпечний fallback]
UNCERTAIN_RESPONSE: The language model output did not satisfy the citation verification
contract after retry (Substantive answer contains no valid source citations.). Please inspect
the retrieved source excerpts directly: [1] arXiv:2412.06860#chunk_0, [2] arXiv:2412.17910#chunk_0,
[3] arXiv:2412.16818#chunk_1, [4] arXiv:2512.17452#chunk_0, [5] arXiv:2412.17217#chunk_1.
```

**Лістинг 5 – Результати проходження всіх 17 модульних тестів проєкту (ЛР 2 – ЛР 4)**

```text
$ py -3.13 -m unittest discover -s tests -v
test_compute_retrieval_metrics ... ok
test_distance_to_similarity ... ok
test_eval_set_integrity_against_corpus ... ok
test_serialize_chunk_metadata_primitives ... ok
test_chunk_corpus_metadata_and_stable_ids ... ok
test_chunk_text_overlap_and_coverage ... ok
test_clean_corpus_filters_short_and_duplicates ... ok
test_normalize_utf8_strips_bom_and_control_chars ... ok
test_strip_html_preserves_math_inequalities ... ok
test_strip_html_removes_tags_and_entities ... ok
test_abstention_detection ... ok
test_bm25_retriever_ranks_exact_term_first ... ok
test_bm25_tokenizer_preserves_compounds_and_subtokens ... ok
test_parse_and_validate_citations_valid_and_hallucinated ... ok
test_rag_pipeline_falls_back_to_uncertain_after_double_violation ... ok
test_rag_pipeline_retries_once_and_recovers ... ok
test_rrf_formula_k60 ... ok
----------------------------------------------------------------------
Ran 17 tests in 0.254s — OK
```

### 4.4 Аналіз сильних і слабких сторін реалізованої системи

Проведені експерименти дали змогу об’єктивно оцінити як переваги побудованої архітектури, так і реальні обмеження, важливі для подальшого вдосконалення системи в лабораторній роботі № 5.

* **Сильні сторони системи:** гібридний пошук RRF ($k = 60$) досяг 100,0 % Recall@1 і MRR@10 = 1,0000 на оцінювальному наборі та впевнено відсікає поодинокий шум обох базових ретриверів (QGEC у Dense та Basque LLM / MobileFineTuner у BM25); детермінований інтерфейсний контракт реально довів свою ефективність — відновив відсутню цитату через retry на `rag_1` та зупинив неперевірену відповідь через `UNCERTAIN_RESPONSE` на `rag_7`; на складному синтетичному запиті `rag_6` система коректно узагальнила одразу 5 статей із точним посиланням `[1]–[5]` за 4,51 с.
* **Обмеження малої 3B-моделі:** компактна 3B-модель (`llama3.2:3b`) виявляє нестабільність у дотриманні інструкцій та логічній узгодженості: на `rag_5` вона точно процитувала `[1]` в першому абзаці (без зростання latency), але суперечила собі в другому абзаці; на `rag_7` проявилася стохастична нестабільність при `temperature = 0,1` (на першому прогоні модель видала коректний `INSUFFICIENT_CONTEXT`, а на повторному — вільну відмову без кодового маркера). Перспективне рішення: перевести генерацію в `temperature = 0,0`, розширити патерни виявлення відмови або застосувати більшу модель класу 7B–8B.
* **Відсутність порогу релевантності у RRF:** оскільки RRF оперує лише відносними рангами, на позадоменному запиті `rag_7` (рецепт морозива) ретривер усе одно повернув 5 слабко пов’язаних чанків через випадкові лексичні збіги («strawberry light ice cream» у CTR-статті та «recipe» у BEACON). Додавання порогу мінімальної косинусної подібності (наприклад, $\text{max\_dense\_sim} < 0{,}35$) або крос-енкодерного реранкера дозволить відсікати позадоменні запити ще до виклику LLM.
* **Повнота корпусу та холодний старт інференсу:** корпус охоплює лише анотації arXiv (без повних текстів, формул і таблиць статей), а перший виклик Ollama після запуску сервера потребує холодного завантаження ваг моделі у відеопам’ять (~178 с на першому прогоні проти 0,49–4,51 с у теплому режимі).

---

## ВИСНОВКИ

У ході виконання лабораторної роботи № 4 розроблено та експериментально верифіковано повну локальну наскрізну RAG-систему «ArXiv-ML Research Assistant», яка об’єднує щільний векторний пошук ChromaDB (`all-MiniLM-L6-v2`), розріджений лексичний пошук BM25 (`BM25Okapi` зі спеціалізованим науковим токенізатором) і гібридне злиття Reciprocal Rank Fusion ($k = 60$) із генерацією на базі локальної LLM `llama3.2:3b` через Ollama та детермінованим інтерфейсним контрактом перевірки цитування.

Кількісне оцінювання на наборі `tests/eval-set.jsonl` (20 запитів) підтвердило підвищення Chunk Recall@1 із 95,0 % (Dense) до 100,0 % (BM25 та Hybrid RRF) і зростання MRR@10 із 0,9750 до 1,0000 за середньої затримки гібридного пошуку 120,22 мс. Якісний аналіз 5 контрастних запитів продемонстрував взаємодоповнюваність BM25 на точних технічних термінах і Dense на перефразованих запитах, а також здатність RRF відсікати шум окремих ретриверів.

Наскрізне тестування 7 запитів через єдиний CLI (`python -m src.cli ask`) показало середній час відповіді 2,45 с у теплому режимі на GPU, відсутність вигаданих посилань на всіх запитах, успішний багатодокументний синтез 5 статей (`rag_6`) та реальне практичне спрацьовування обох захисних механізмів контракту — автоматичного retry (`rag_1`) і безпечного fallback `UNCERTAIN_RESPONSE` (`rag_7`). Усі 17 модульних тестів проєкту успішно проходять, а виявлені слабкі сторони (поріг релевантності, стабільність 3B-моделі) визначено як цільові напрями оцінювання та вдосконалення в лабораторній роботі № 5.

---

## ПОСИЛАННЯ НА РЕПОЗИТОРІЙ GITHUB ТА ВІДЕОЗАПИС ЗАХИСТУ

* **Публічний репозиторій проєкту на GitHub:**
  * https://github.com/NureHmyrakMykhailo/rag-project-hmyrak
  * https://github.com/NureKucheriavenkoKristina/rag-project-kulyk
* **Тег релізу лабораторної роботи № 4:**
  * https://github.com/NureHmyrakMykhailo/rag-project-hmyrak/releases/tag/lab-4
  * https://github.com/NureKucheriavenkoKristina/rag-project-kulyk/releases/tag/lab4
* **Основні модулі ЛР 4 у репозиторії:** `src/retrieval/{dense,bm25,hybrid,generator,validator,rag_pipeline,benchmark}.py`, `src/cli.py`, `tests/test_retrieval.py`, звіт Markdown: `reports/lab-4/report.md`.
* **Посилання на відеозапис захисту (за асинхронної форми захисту):** https://youtu.be/8KteXKjrfDw

---

## ДЕКЛАРАЦІЯ ЩОДО ВИКОРИСТАННЯ ІНСТРУМЕНТІВ ШТУЧНОГО ІНТЕЛЕКТУ

Відповідно до вимог розділу 7 методичних вказівок до виконання лабораторних робіт наведено відомості щодо застосування інструментів штучного інтелекту під час виконання цієї роботи:

1. **Перелік застосованих сервісів та моделей ШІ:** Google Gemini (у режимі coding assistant для довідкових консультацій, станом на грудень 2026 року), а також локальна мовна модель `llama3.2:3b` (Meta Llama 3.2 через Ollama 0.40.21) безпосередньо як компонент генеративного етапу RAG-системи.
2. **Роль (capacity), у якій використовувався ШІ:** обмежена допоміжна роль — довідкові підказки щодо API бібліотек (`rank_bm25`, `ollama`), допомога з налаштуванням стилю графіків `matplotlib`, підбір регулярних виразів і мовно-стилістична вичитка звіту за ДСТУ 3008:2015. Проєктування архітектури, реалізацію пошукового та генеративного пайплайна, підбір параметрів ($k = 60$, `temperature = 0,1`), проведення експериментів, налагодження й аналіз результатів виконано автором самостійно.
3. **Розділи звіту та фрагменти програмного коду:** окремі допоміжні фрагменти — оформлення графіків у `src/retrieval/benchmark.py`, шаблони регулярних виразів парсингу цитат у `src/retrieval/validator.py`, частина кейсів у `tests/test_retrieval.py` та орфографічно-стилістична редактура `reports/lab-4/report.{md,docx,pdf}`.
4. **Відомості про здійснену перевірку отриманих результатів:** самостійно виконано локальне встановлення Ollama 0.40.21 (усунено зависання пакетного менеджера `winget` шляхом прямого завантаження інсталятора через `curl.exe`) та завантаження моделі `llama3.2:3b`; під час тестування виявлено й виправлено дефект токенізатора `tokenize_for_bm25()` (для токена «3-bit» не додавався субтокен «bit» через перевірку довжини після фільтрації); проведено повторний теплий бенчмарк `eval-lab4` (усунено спотворення графіка холодним стартом 178,5 с на першому зверненні); підтверджено проходження 17/17 тестів та звірено всі відповіді й метрики з JSON-артефактами.
5. **Спостереження щодо застосування ШІ у задачах розроблення RAG-систем:** практичний запуск локальної 3B-моделі на реальних наукових запитах показав, що навіть при 100 % точності пошуку мала LLM може пропускати цитати (`rag_1`), самосуперечити (`rag_5`) або не дотримуватися точного маркера відмови (`rag_7`). Це підтверджує, що детермінований інтерфейсний контракт із retry та fallback є критично необхідним шаром надійності будь-якої RAG-системи.

Автор підтверджує повну відповідальність за коректність змісту звіту, правдивість експериментальних вимірювань і працездатність програмного коду.

---

## ПЕРЕЛІК ВИКОРИСТАНИХ ДЖЕРЕЛ

1. Методичні вказівки до виконання лабораторних робіт з дисципліни «Технології розробки гібридних систем штучного інтелекту» для здобувачів 2-го (магістерського) рівня вищої освіти спеціальності F2 «Інженерія програмного забезпечення» / упоряд. Д. С. Дашенков. Харків : ХНУРЕ, 2026. 32 с.
2. ДСТУ 3008:2015. Інформація та документація. Звіти у сфері науки і техніки. Структура та правила оформлювання. [Чинний від 2017-07-01]. Київ : ДП «УкрНДНЦ», 2016. 26 с.
3. Robertson S., Zaragoza H. The Probabilistic Relevance Framework: BM25 and Beyond // *Foundations and Trends in Information Retrieval*. 2009. Т. 3, № 4. С. 333–389.
4. Cormack G. V., Clarke C. L. A., Buettcher S. Reciprocal Rank Fusion outperforms Condorcet and individual Rank Learning Methods // *Proceedings of the 32nd International ACM SIGIR Conference on Research and Development in Information Retrieval*. New York : ACM, 2009. С. 758–759.
5. Lewis P., Perez E., Piktus A. et al. Retrieval-Augmented Generation for Knowledge-Intensive NLP Tasks // *Advances in Neural Information Processing Systems (NeurIPS)*. 2020. Т. 33. С. 9459–9474.
6. Ollama — Run Large Language Models Locally. Documentation & Python SDK. URL: https://docs.ollama.com/ (дата звернення: 11.12.2026).
7. rank-bm25: A Collection of BM25 Algorithms in Python. URL: https://github.com/dorianbrown/rank_bm25 (дата звернення: 11.12.2026).