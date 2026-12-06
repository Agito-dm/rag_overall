import json

import pytest

from rag_overall.prompts import build_context, build_user_prompt
from rag_overall.schemas import RetrievedChunk


def make_chunk() -> RetrievedChunk:
    return RetrievedChunk(
        document_id="doc_001",
        source_name="chunking.txt",
        chunk_id="chunk_001",
        text='Overlap сохраняет "смысловой контекст".',
        distance=0.2,
    )


def test_build_context() -> None:
    chunk = make_chunk()

    assert build_context([chunk]) == [
        {
            "chunk_id": chunk.chunk_id,
            "source_name": chunk.source_name,
            "text": chunk.text,
        }
    ]


def test_build_context_empty() -> None:
    assert build_context([]) == []


def test_build_user_prompt() -> None:
    chunk = make_chunk()
    question = "Зачем нужен overlap?"

    prompt = build_user_prompt(f"  {question}  ", [chunk])
    payload = json.loads(prompt)

    assert payload["question"] == question
    assert payload["context"] == build_context([chunk])


@pytest.mark.parametrize("question", ["", "   ", "\n"])
def test_build_user_prompt_empty_question(question: str) -> None:
    with pytest.raises(ValueError, match="Вопрос"):
        build_user_prompt(question, [])
