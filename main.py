import argparse
import logging

import weaviate
from google import genai
from google.genai.errors import APIError
from weaviate.exceptions import WeaviateBaseError

from rag_overall.chunking import chunk_documents
from rag_overall.config import (
    PROJECT_ROOT,
    WEAVIATE_GRPC_PORT,
    WEAVIATE_HOST,
    WEAVIATE_HTTP_PORT,
    load_embedding_interval,
    load_gemini_api_key,
    load_generation_interval,
)
from rag_overall.embedder import Embedder
from rag_overall.generator import Generator
from rag_overall.loader import load_documents
from rag_overall.retriever import retrieve
from rag_overall.schemas import Chunk
from rag_overall.weaviate_store import (
    COLLECTION_NAME,
    ensure_collection,
    index_chunk,
)

logger = logging.getLogger(__name__)

RETRIEVAL_DEMO_CASES = (
    ("Зачем нужен overlap?", "03_chunking.txt"),
    (
        "Как очистить текст от лишних пробелов и пустых строк?",
        "02_document_preprocessing.txt",
    ),
    (
        "Для чего нужны векторные представления текста?",
        "04_embeddings.txt",
    ),
    (
        "Как избежать дублирования объектов при повторной индексации?",
        "05_weaviate.txt",
    ),
    (
        "Почему языковая модель должна опираться на найденный контекст?",
        "07_grounded_generation.txt",
    ),
)
GENERATION_DEMO_CASES = (
    (
        "Зачем нужен overlap?",
        "03_chunking.txt",
    ),
    (
        "Для чего нужны векторные представления текста?",
        "04_embeddings.txt",
    ),
    (
        "Как избежать дублирования объектов при повторной индексации?",
        "05_weaviate.txt",
    ),
    (
        "Какие метки источников используются в демонстрации «Фонарь»?",
        "07_grounded_generation.txt",
    ),
    (
        "Какого цвета карточка проверки источников в учебной серии «Маяк»?",
        "08_rag_evaluation.txt",
    ),
)


def run_index(chunks: list[Chunk]) -> None:
    """Индексирует чанки в Weaviate."""
    inserted = 0
    skipped = 0

    with (
        weaviate.connect_to_local(
            host=WEAVIATE_HOST,
            port=WEAVIATE_HTTP_PORT,
            grpc_port=WEAVIATE_GRPC_PORT,
        ) as client,
        genai.Client(api_key=load_gemini_api_key()) as gemini,
    ):
        ensure_collection(client)
        embedder = Embedder(gemini, load_embedding_interval())

        for index, chunk in enumerate(chunks, start=1):
            if index_chunk(client, embedder, chunk):
                inserted += 1
                status = "добавлен"
            else:
                skipped += 1
                status = "пропущен"

            print(
                f"[{index}/{len(chunks)}] {chunk.chunk_id}: {status}",
                flush=True,
            )

        collection = client.collections.use(COLLECTION_NAME)
        total = collection.aggregate.over_all(total_count=True).total_count

    print(f"\nДобавлено: {inserted}")
    print(f"Пропущено: {skipped}")
    print(f"Всего объектов в Weaviate: {total}")

    if total != len(chunks):
        raise ValueError(
            "Количество объектов не совпадает с количеством чанков. "
            "Необходимо перестроить индекс."
        )


def run_retrieval(query: str | None, top_k: int) -> None:
    """Выполняет одиночный поиск или серию демонстрационных запросов."""
    if query is not None and not query.strip():
        raise ValueError("Поисковый запрос не должен быть пустым.")

    if top_k <= 0:
        raise ValueError("top_k должен быть больше нуля.")

    demo = query is None
    cases = RETRIEVAL_DEMO_CASES if demo else ((query, None),)

    hits_at_1 = 0
    hits_at_k = 0

    with (
        weaviate.connect_to_local(
            host=WEAVIATE_HOST,
            port=WEAVIATE_HTTP_PORT,
            grpc_port=WEAVIATE_GRPC_PORT,
        ) as client,
        genai.Client(api_key=load_gemini_api_key()) as gemini,
    ):
        if not client.collections.exists(COLLECTION_NAME):
            raise ValueError("Коллекция не найдена. Выполните python main.py --index.")

        embedder = Embedder(gemini, load_embedding_interval())

        for question, expected_source in cases:
            results = retrieve(client, embedder, question, top_k=top_k)

            print(f"\nЗапрос: {question}")
            print(f"Top-k: {top_k}")
            print(f"Найдено чанков: {len(results)}")

            if not results:
                print("Результаты поиска отсутствуют.")

            for rank, chunk in enumerate(results, start=1):
                print(f"\n--- Результат {rank} ---")
                print(f"Distance: {chunk.distance:.4f}")
                print(f"Source: {chunk.source_name}")
                print(f"Chunk ID: {chunk.chunk_id}")

                if not demo:
                    print(f"Document ID: {chunk.document_id}")
                    print(f"Text:\n{chunk.text}")

            if expected_source is not None:
                sources = [chunk.source_name for chunk in results]

                hit_at_1 = expected_source in sources[:1]
                hit_at_k = expected_source in sources

                hits_at_1 += int(hit_at_1)
                hits_at_k += int(hit_at_k)

                print(f"\nОжидаемый источник: {expected_source}")
                print(f"Hit@1: {hit_at_1}")
                print(f"Hit@{top_k}: {hit_at_k}")

    if demo:
        total = len(cases)

        print("\n=== Итоги демонстрации ===")
        print(f"Вопросов: {total}")
        print(f"Hit@1: {hits_at_1}/{total} ({hits_at_1 / total:.1%})")
        print(f"Hit@{top_k}: {hits_at_k}/{total} ({hits_at_k / total:.1%})")


def run_ask(question: str, top_k: int) -> None:
    """Выполняет полный цикл RAG и выводит ответ с источниками."""
    if not question.strip():
        raise ValueError("Вопрос не должен быть пустым.")

    if top_k <= 0:
        raise ValueError("top_k должен быть больше нуля.")

    with (
        weaviate.connect_to_local(
            host=WEAVIATE_HOST,
            port=WEAVIATE_HTTP_PORT,
            grpc_port=WEAVIATE_GRPC_PORT,
        ) as client,
        genai.Client(api_key=load_gemini_api_key()) as gemini,
    ):
        if not client.collections.exists(COLLECTION_NAME):
            raise ValueError("Коллекция не найдена. Выполните python main.py --index.")

        embedder = Embedder(gemini, load_embedding_interval())
        generator = Generator(gemini, load_generation_interval())

        chunks = retrieve(
            client,
            embedder,
            question,
            top_k=top_k,
        )

        result = generator.generate(question, chunks)

    print(f"\nВопрос: {question}")
    print(f"Найдено чанков: {len(chunks)}")
    print(f"\nОтвет:\n{result.answer}")

    print("\nИсточники:")

    if not result.source_chunk_ids:
        print("Отсутствуют.")
        return

    chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}

    for chunk_id in result.source_chunk_ids:
        chunk = chunks_by_id[chunk_id]

        print(f"- Source: {chunk.source_name}")
        print(f"  Chunk ID: {chunk.chunk_id}")
        print(f"  Distance: {chunk.distance:.4f}")


def run_generation_demo(top_k: int) -> None:
    """Сравнивает обычную генерацию и RAG на одинаковых вопросах."""
    if top_k <= 0:
        raise ValueError("top_k должен быть больше нуля.")

    with (
        weaviate.connect_to_local(
            host=WEAVIATE_HOST,
            port=WEAVIATE_HTTP_PORT,
            grpc_port=WEAVIATE_GRPC_PORT,
        ) as client,
        genai.Client(api_key=load_gemini_api_key()) as gemini,
    ):
        if not client.collections.exists(COLLECTION_NAME):
            raise ValueError("Коллекция не найдена. Выполните python main.py --index.")

        embedder = Embedder(gemini, load_embedding_interval())
        generator = Generator(gemini, load_generation_interval())

        total = len(GENERATION_DEMO_CASES)

        for index, (question, expected_source) in enumerate(
            GENERATION_DEMO_CASES,
            start=1,
        ):
            print("\n" + "=" * 70)
            print(f"Вопрос [{index}/{total}]: {question}", flush=True)
            print(f"Ожидаемый источник: {expected_source}")

            baseline = generator.generate_without_context(question)

            print(f"\nБез retrieval:\n{baseline}", flush=True)

            chunks = retrieve(
                client,
                embedder,
                question,
                top_k=top_k,
            )

            result = generator.generate(question, chunks)

            print(f"\nС retrieval:\n{result.answer}")
            print(f"Недостаточный контекст: {result.insufficient_context}")

            print("\nНайденный контекст:")

            for rank, chunk in enumerate(chunks, start=1):
                print(f"\n--- Chunk {rank} ---")
                print(f"Source: {chunk.source_name}")
                print(f"Chunk ID: {chunk.chunk_id}")
                print(f"Distance: {chunk.distance:.4f}")
                print(f"Text: {chunk.text}")

            chunks_by_id = {chunk.chunk_id: chunk for chunk in chunks}

            print("\nИсточники ответа:")

            if not result.source_chunk_ids:
                print("Отсутствуют.")

            for chunk_id in result.source_chunk_ids:
                chunk = chunks_by_id[chunk_id]

                print(
                    f"- {chunk.source_name} | "
                    f"{chunk.chunk_id} | "
                    f"distance={chunk.distance:.4f}"
                )

            cited_sources = {
                chunks_by_id[chunk_id].source_name
                for chunk_id in result.source_chunk_ids
            }

            print(
                "\nОжидаемый источник указан в ответе: "
                f"{expected_source in cited_sources}",
                flush=True,
            )

    print("\n=== Сравнительный эксперимент завершён ===")
    print(f"Проверено вопросов: {total}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Учебный RAG-пайплайн")

    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--chunks",
        action="store_true",
        help="Показать разбиение документов на чанки.",
    )
    modes.add_argument(
        "--index",
        action="store_true",
        help="Загрузить чанки и embeddings в Weaviate.",
    )
    modes.add_argument(
        "--query",
        type=str,
        help="Выполнить семантический поиск по вопросу.",
    )
    modes.add_argument(
        "--retrieval-demo",
        action="store_true",
        help="Выполнить демонстрационную серию поисковых запросов.",
    )
    modes.add_argument(
        "--ask",
        type=str,
        help="Получить RAG-ответ на основе базы знаний.",
    )
    modes.add_argument(
        "--generation-demo",
        action="store_true",
        help="Сравнить ответы LLM с retrieval и без retrieval.",
    )

    parser.add_argument(
        "--top-k",
        type=int,
        default=3,
        help="Максимальное количество найденных чанков.",
    )

    parser.add_argument("--chunk-size", type=int, default=400)
    parser.add_argument("--overlap", type=int, default=80)
    args = parser.parse_args()

    logging.basicConfig(format="%(levelname)s: %(message)s")
    knowledge_base = PROJECT_ROOT / "knowledge_base"

    try:
        if args.generation_demo:
            run_generation_demo(args.top_k)
            return 0
        if args.ask is not None:
            run_ask(args.ask, args.top_k)
            return 0
        if args.query is not None or args.retrieval_demo:
            run_retrieval(args.query, args.top_k)
            return 0

        documents = load_documents(knowledge_base)

        if not documents:
            logger.error("В базе знаний нет непустых .txt-файлов.")
            return 1

        print(f"Загружено документов: {len(documents)}")
        for document in documents:
            print(f"{document.source_name} — {len(document.text)} символов")

        if args.chunks or args.index:
            chunks = chunk_documents(
                documents,
                chunk_size=args.chunk_size,
                overlap=args.overlap,
            )

            print(f"\nВсего чанков: {len(chunks)}")
            print(f"Размер чанка: {args.chunk_size}")
            print(f"Перекрытие: {args.overlap}")

            if args.chunks:
                for chunk in chunks[:3]:
                    print(
                        f"\nchunk_id={chunk.chunk_id}\n"
                        f"document_id={chunk.document_id}\n"
                        f"source_name={chunk.source_name}\n"
                        f"length={len(chunk.text)}"
                    )
                    print(f"Текст: {chunk.text[:120]!r}")

            if args.index:
                run_index(chunks)

    except (OSError, ValueError, APIError, WeaviateBaseError) as error:
        logger.error("Ошибка выполнения: %s", error)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
