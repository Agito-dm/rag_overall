# rag_overall

Учебная RAG-система на Python, Gemini API и Weaviate
для ответов на вопросы по локальной базе знаний.

## Архитектура

    Documents
        -> Preprocessing
        -> Chunking
        -> Embeddings
        -> Weaviate
        -> Semantic Retrieval
        -> LLM Answer + Sources

На текущем этапе реализован полный цикл RAG:
загрузка документов, chunking, получение embeddings,
индексация в Weaviate, semantic retrieval и генерация
ответов с указанием источников.

Дополнительно реализовано сравнение обычной LLM
и RAG-системы на одинаковых вопросах.

Оценка слабого контекста и подбор порога релевантности
будут выполнены на следующем этапе.


## Технологический стек

- Python 3.12
- Weaviate 1.39.17
- Docker Compose
- Gemini Embedding API
- Gemini Generation API
- Google Gen AI SDK
- Pydantic
- pytest
- Ruff

## Установка

    git clone https://github.com/Agito-dm/rag_overall.git
    cd rag_overall

    conda create -n rag_overall python=3.12 -y
    conda activate rag_overall

    python -m pip install -e ".[dev]"
    python -m pip check


## Конфигурация

При первом запуске создать локальный файл окружения:

    Copy-Item .env.example .env

Получить API-ключ в [Google AI Studio](https://aistudio.google.com/apikey).

Указать действующий ключ в файле `.env`:

    GEMINI_API_KEY=your_api_key
    EMBEDDING_REQUEST_INTERVAL_SECONDS=1
    GENERATION_REQUEST_INTERVAL_SECONDS=5

Переменная `EMBEDDING_REQUEST_INTERVAL_SECONDS`
задаёт минимальный интервал между началами запросов embeddings.

По умолчанию используется интервал 1 секунда,
что ограничивает частоту последовательных запросов
примерно до 60 RPM в рамках одного экземпляра Embedder.

Значение `0` отключает искусственную задержку.

При необходимости интервал можно изменить в `.env`
с учётом действующих квот Gemini API.

Переменная `GENERATION_REQUEST_INTERVAL_SECONDS`
задаёт минимальный интервал между началами запросов
к генеративной модели.

По умолчанию используется интервал 5 секунд,
что соответствует примерно 12 последовательным
запросам в минуту в рамках одного экземпляра Generator.

Файл `.env` исключён из Git.
Не публикуйте действующий API-ключ в репозитории.


## Запуск Weaviate

Открыть Docker Desktop и убедиться,
что Docker Engine запущен.

    docker compose up -d
    docker compose ps

Проверка готовности:

    curl.exe -i http://127.0.0.1:8081/v1/.well-known/ready

HTTP API: `127.0.0.1:8081`.

gRPC: `127.0.0.1:50051`.

## Использование

Загрузка и очистка документов:

    python main.py

Демонстрация chunking:

    python main.py --chunks

Изменение параметров разбиения для экспериментов:

    python main.py --chunks --chunk-size 250 --overlap 50

Индексация базы знаний:

    python main.py --index

Повторная индексация неизменённой базы
не создаёт дубли и не требует новых embeddings.

### Семантический поиск

После индексации базы знаний:

    python main.py --query "Зачем нужен overlap?"

Изменение количества результатов:

    python main.py --query "Что такое embeddings?" --top-k 5

Демонстрационная серия из пяти вопросов:

    python main.py --retrieval-demo

Система возвращает релевантные чанки,
cosine distance и метаданные источников.

Демонстрационный режим дополнительно
выводит метрики Hit@1 и Hit@k.


### Grounded Generation

Получение ответа на основе базы знаний:

    python main.py --ask "Зачем нужен overlap?"

Изменение количества найденных чанков:

    python main.py --ask "Что такое embeddings?" --top-k 5

Сравнение обычной LLM и RAG на пяти вопросах:

    python main.py --generation-demo

Для генерации используется модель gemini-3.5-flash-lite.

Ответ сопровождается источниками:

- Source — имя исходного документа.
- Chunk ID — идентификатор использованного фрагмента.
- Distance — cosine distance между вопросом и чанком.

Меньшее значение distance соответствует большей
близости векторов.

Идентификаторы источников проверяются относительно
контекста, переданного языковой модели.

Если необходимая информация отсутствует,
система возвращает сообщение о недостаточном контексте.
На текущем этапе это определяется по отсутствию чанков
или решению LLM.


## База знаний и индексация

Локальная база находится в `knowledge_base/`
и содержит восемь текстовых документов.

Параметры индексации:

- Chunk size: 400 символов.
- Overlap: 80 символов.
- Embedding model: gemini-embedding-001.
- Embedding dimensions: 768.
- Vector index: HNSW.
- Distance metric: cosine.
- Weaviate collection: KnowledgeChunk.

При стандартной конфигурации создаётся 25 чанков.


### Перестроение индекса

Повторный запуск индексации неизменённой базы
не создаёт дубли и не требует новых embeddings.

При изменении документов, параметров chunking,
embedding-модели или размерности векторов
необходимо перестроить коллекцию.

Для этого при запущенном Weaviate удалить
существующую коллекцию KnowledgeChunk:

    curl.exe -f -X DELETE http://127.0.0.1:8081/v1/schema/KnowledgeChunk

Внимание: команда удаляет коллекцию вместе со всеми
сохранёнными в ней объектами и векторами.

После успешного удаления выполнить:

    python main.py --index
    python -m pytest tests/integration_tests -m integration -v -s

Коллекция будет создана заново, а embeddings
будут получены для всех актуальных чанков.

При использовании нестандартных параметров chunking
интеграционный тест необходимо согласовать с ними.


## Ограничения

- Используется символьное разбиение текста.
- Индексация выполняется последовательно.
- При изменении документов, модели или параметров
  chunking необходимо перестроить коллекцию.
- Автоматическая синхронизация изменённых
  и удалённых документов не реализована.
- Порог релевантности retrieval пока не используется.
- Проверка идентификаторов источников не гарантирует
  фактическую достоверность ответа.
- Оценка генерации проведена на небольшой выборке.


## Тестирование

### Unit-тесты

    python -m pytest -q

По умолчанию запускаются только unit-тесты.
Для них не требуется запущенный Weaviate
или действующий Gemini API-ключ.

### Интеграционные тесты

После запуска Weaviate и индексации базы знаний:

    python -m pytest tests/integration_tests -m integration -v -s

Проверяются:

- доступность Weaviate и наличие коллекции;
- количество сохранённых объектов;
- уникальность и соответствие UUID;
- соответствие текстов и метаданных исходным чанкам;
- размерность и корректность embeddings;
- L2-норма векторов.

Интеграционные тесты не выполняют запросы к Gemini API
и не изменяют содержимое векторной базы.

### Проверка качества кода

    python -m ruff check .
    python -m ruff format --check .


## Документация

- [План проекта](docs/roadmap.md)
- [День 1 — Document Loading](docs/day01_report.md)
- [День 2 — Chunking](docs/day02_report.md)
- [День 3 — Weaviate & Embeddings](docs/day03_report.md)
- [День 4 — Semantic Retrieval](docs/day04_report.md)
- [День 5 — Grounded Generation](docs/day05_report.md)
