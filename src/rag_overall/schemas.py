from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Document(BaseModel):
    """Текст документа и метаданные его источника."""

    document_id: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    text: str = Field(min_length=1)


class Chunk(BaseModel):
    """Фрагмент исходного документа с метаданными."""

    document_id: str = Field(min_length=1)
    source_name: str = Field(min_length=1)
    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class RetrievedChunk(Chunk):
    """Найденный фрагмент с расстоянием до запроса."""

    distance: float = Field(allow_inf_nan=False)


class GroundedAnswer(BaseModel):
    """Ответ LLM, основанный на найденном контексте."""

    model_config = ConfigDict(str_strip_whitespace=True)

    answer: str
    source_chunk_ids: list[str]
    insufficient_context: bool

    @model_validator(mode="after")
    def validate_answer(self) -> Self:
        if not self.answer:
            raise ValueError("Ответ не должен быть пустым.")

        if any(not chunk_id for chunk_id in self.source_chunk_ids):
            raise ValueError("Идентификатор чанка не должен быть пустым.")

        if len(self.source_chunk_ids) != len(set(self.source_chunk_ids)):
            raise ValueError("Идентификаторы чанков не должны повторяться.")

        if self.insufficient_context and self.source_chunk_ids:
            raise ValueError(
                "При недостаточном контексте источники должны отсутствовать."
            )

        if not self.insufficient_context and not self.source_chunk_ids:
            raise ValueError("Ответ на основе контекста должен содержать источники.")

        return self
