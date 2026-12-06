import json
from unittest.mock import Mock

import pytest

from rag_overall.config import GENERATION_MODEL
from rag_overall.generator import Generator
from rag_overall.prompts import (
    GROUNDED_SYSTEM_PROMPT,
    INSUFFICIENT_CONTEXT_ANSWER,
)
from rag_overall.schemas import GroundedAnswer, RetrievedChunk


def make_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        document_id="doc_001",
        source_name="chunking.txt",
        chunk_id="chunk_001",
        text="Overlap сохраняет смысловой контекст.",
        distance=0.2,
    )


def make_client(
    raw_answer: str | None,
) -> Mock:
    client = Mock()
    client.models.generate_content.return_value = Mock(text=raw_answer)
    return client


def make_valid_answer() -> str:
    return GroundedAnswer(
        answer="Overlap сохраняет контекст.",
        source_chunk_ids=["chunk_001"],
        insufficient_context=False,
    ).model_dump_json()


def test_generate_grounded_answer() -> None:
    client = make_client(make_valid_answer())
    generator = Generator(client, request_interval_seconds=0)
    chunk = make_chunk()

    result = generator.generate("Зачем нужен overlap?", [chunk])

    assert result.answer == "Overlap сохраняет контекст."
    assert result.source_chunk_ids == [chunk.chunk_id]
    assert result.insufficient_context is False

    client.models.generate_content.assert_called_once()

    kwargs = client.models.generate_content.call_args.kwargs
    payload = json.loads(kwargs["contents"])
    config = kwargs["config"]

    assert kwargs["model"] == GENERATION_MODEL
    assert payload["question"] == "Зачем нужен overlap?"
    assert payload["context"][0]["text"] == chunk.text
    assert config.system_instruction == GROUNDED_SYSTEM_PROMPT
    assert config.response_mime_type == "application/json"
    assert config.response_json_schema == GroundedAnswer.model_json_schema()


def test_generate_empty_context() -> None:
    client = make_client(None)
    generator = Generator(client, request_interval_seconds=0)

    result = generator.generate("Что такое RAG?", [])

    assert result.answer == INSUFFICIENT_CONTEXT_ANSWER
    assert result.insufficient_context is True
    assert result.source_chunk_ids == []

    client.models.generate_content.assert_not_called()


def test_generate_insufficient_context() -> None:
    raw_answer = GroundedAnswer(
        answer="Недостаточно информации.",
        source_chunk_ids=[],
        insufficient_context=True,
    ).model_dump_json()

    client = make_client(raw_answer)
    generator = Generator(client, request_interval_seconds=0)

    result = generator.generate("Неизвестный вопрос", [make_chunk()])

    assert result.answer == INSUFFICIENT_CONTEXT_ANSWER
    assert result.insufficient_context is True
    assert result.source_chunk_ids == []


def test_generate_unknown_source() -> None:
    raw_answer = GroundedAnswer(
        answer="Ответ модели.",
        source_chunk_ids=["chunk_999"],
        insufficient_context=False,
    ).model_dump_json()

    client = make_client(raw_answer)
    generator = Generator(client, request_interval_seconds=0)

    with pytest.raises(ValueError, match="chunk_999"):
        generator.generate("Вопрос", [make_chunk()])


@pytest.mark.parametrize(
    "raw_answer",
    [
        None,
        "",
        "   ",
        "{invalid json}",
    ],
)
def test_generate_invalid_response(raw_answer: str | None) -> None:
    client = make_client(raw_answer)
    generator = Generator(client, request_interval_seconds=0)

    with pytest.raises(ValueError):
        generator.generate("Вопрос", [make_chunk()])


def test_generate_empty_question() -> None:
    client = make_client(None)
    generator = Generator(client, request_interval_seconds=0)

    with pytest.raises(ValueError, match="Вопрос"):
        generator.generate("   ", [make_chunk()])

    client.models.generate_content.assert_not_called()


@pytest.mark.parametrize("interval", [-1.0, float("inf"), float("nan")])
def test_invalid_request_interval(interval: float) -> None:
    with pytest.raises(ValueError, match="интервал"):
        Generator(make_client(None), request_interval_seconds=interval)


def test_generation_rate_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    clock = Mock(side_effect=[0.0, 2.0, 5.0])
    sleeper = Mock()

    monkeypatch.setattr("rag_overall.generator.monotonic", clock)
    monkeypatch.setattr("rag_overall.generator.sleep", sleeper)

    client = make_client(make_valid_answer())
    generator = Generator(client, request_interval_seconds=5)
    chunk = make_chunk()

    generator.generate("Первый вопрос", [chunk])
    generator.generate("Второй вопрос", [chunk])

    sleeper.assert_called_once_with(3.0)
    assert client.models.generate_content.call_count == 2


def test_generate_without_context() -> None:
    client = make_client("  Ответ обычной LLM.  ")
    generator = Generator(client, request_interval_seconds=0)

    result = generator.generate_without_context("  Что такое RAG?  ")

    assert result == "Ответ обычной LLM."

    client.models.generate_content.assert_called_once()

    kwargs = client.models.generate_content.call_args.kwargs

    assert kwargs["model"] == GENERATION_MODEL
    assert kwargs["contents"] == "Что такое RAG?"
    assert kwargs["config"].response_json_schema is None


@pytest.mark.parametrize("raw_answer", [None, "", "   "])
def test_without_context_invalid_response(
    raw_answer: str | None,
) -> None:
    client = make_client(raw_answer)
    generator = Generator(client, request_interval_seconds=0)

    with pytest.raises(ValueError, match="пустой ответ"):
        generator.generate_without_context("Что такое RAG?")


def test_without_context_empty_question() -> None:
    client = make_client(None)
    generator = Generator(client, request_interval_seconds=0)

    with pytest.raises(ValueError, match="Вопрос"):
        generator.generate_without_context("   ")

    client.models.generate_content.assert_not_called()
