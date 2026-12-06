import pytest
from pydantic import ValidationError

from rag_overall.schemas import GroundedAnswer


def test_grounded_answer() -> None:
    result = GroundedAnswer(
        answer="Overlap сохраняет контекст.",
        source_chunk_ids=["chunk_001"],
        insufficient_context=False,
    )

    assert result.source_chunk_ids == ["chunk_001"]
    assert result.insufficient_context is False


def test_insufficient_context_answer() -> None:
    result = GroundedAnswer(
        answer="Недостаточно информации.",
        source_chunk_ids=[],
        insufficient_context=True,
    )

    assert result.insufficient_context is True
    assert result.source_chunk_ids == []


@pytest.mark.parametrize(
    ("answer", "source_chunk_ids", "insufficient_context"),
    [
        ("", ["chunk_001"], False),
        ("   ", ["chunk_001"], False),
        ("Ответ", [], False),
        ("Недостаточно данных", ["chunk_001"], True),
        ("Ответ", ["chunk_001", "chunk_001"], False),
        ("Ответ", ["   "], False),
    ],
)
def test_invalid_grounded_answer(
    answer: str,
    source_chunk_ids: list[str],
    insufficient_context: bool,
) -> None:
    with pytest.raises(ValidationError):
        GroundedAnswer(
            answer=answer,
            source_chunk_ids=source_chunk_ids,
            insufficient_context=insufficient_context,
        )
