from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from rag_overall.retriever import retrieve
from rag_overall.schemas import RetrievedChunk
from rag_overall.weaviate_store import COLLECTION_NAME


def test_retrieve_returns_ranked_chunks() -> None:
    client = MagicMock()
    embedder = MagicMock()

    query_vector = [0.1] * 768
    embedder.embed_text.return_value = query_vector

    collection = client.collections.use.return_value

    collection.query.near_vector.return_value = SimpleNamespace(
        objects=[
            SimpleNamespace(
                properties={
                    "document_id": "03_chunking.txt",
                    "source_name": "03_chunking.txt",
                    "chunk_id": f"03_chunking.txt:{index:03d}",
                    "text": f"Тестовый фрагмент {index}",
                },
                metadata=SimpleNamespace(distance=distance),
            )
            for index, distance in enumerate([0.15, 0.24, 0.38])
        ]
    )

    results = retrieve(
        client,
        embedder,
        "  Зачем нужен overlap?  ",
        top_k=3,
    )

    assert len(results) == 3
    assert all(isinstance(item, RetrievedChunk) for item in results)
    assert [item.distance for item in results] == [0.15, 0.24, 0.38]

    assert results[0].chunk_id == "03_chunking.txt:000"
    assert results[0].source_name == "03_chunking.txt"
    assert results[0].text == "Тестовый фрагмент 0"

    embedder.embed_text.assert_called_once_with(
        "Зачем нужен overlap?",
        task_type="RETRIEVAL_QUERY",
    )

    client.collections.use.assert_called_once_with(COLLECTION_NAME)

    collection.query.near_vector.assert_called_once()

    arguments = collection.query.near_vector.call_args.kwargs

    assert arguments["near_vector"] == query_vector
    assert arguments["limit"] == 3
    assert arguments["target_vector"] == "default"
    assert arguments["return_metadata"].distance is True


@pytest.mark.parametrize(
    ("query", "top_k"),
    [
        pytest.param("", 3, id="empty-query"),
        pytest.param(" \t\n ", 3, id="whitespace-query"),
        pytest.param("Вопрос", 0, id="zero-top-k"),
        pytest.param("Вопрос", -1, id="negative-top-k"),
    ],
)
def test_retrieve_invalid_parameters(query: str, top_k: int) -> None:
    client = MagicMock()
    embedder = MagicMock()

    with pytest.raises(ValueError):
        retrieve(client, embedder, query, top_k=top_k)

    embedder.embed_text.assert_not_called()
    client.collections.use.assert_not_called()


def test_retrieve_empty_results() -> None:
    client = MagicMock()
    embedder = MagicMock()

    collection = client.collections.use.return_value
    collection.query.near_vector.return_value = SimpleNamespace(objects=[])

    assert retrieve(client, embedder, "Вопрос") == []


def test_retrieve_missing_distance() -> None:
    client = MagicMock()
    embedder = MagicMock()

    collection = client.collections.use.return_value

    collection.query.near_vector.return_value = SimpleNamespace(
        objects=[
            SimpleNamespace(
                properties={
                    "document_id": "01.txt",
                    "source_name": "01.txt",
                    "chunk_id": "01.txt:000",
                    "text": "Тестовый текст",
                },
                metadata=SimpleNamespace(distance=None),
            )
        ]
    )

    with pytest.raises(ValueError, match="distance"):
        retrieve(client, embedder, "Вопрос")
