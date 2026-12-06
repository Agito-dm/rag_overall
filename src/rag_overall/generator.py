import logging
import math
from time import monotonic, sleep

from google import genai
from google.genai import types

from rag_overall.config import (
    DEFAULT_GENERATION_INTERVAL,
    GENERATION_MODEL,
)
from rag_overall.prompts import (
    GROUNDED_SYSTEM_PROMPT,
    INSUFFICIENT_CONTEXT_ANSWER,
    build_user_prompt,
)
from rag_overall.schemas import GroundedAnswer, RetrievedChunk

logger = logging.getLogger(__name__)


def insufficient_answer() -> GroundedAnswer:
    """Возвращает стандартный ответ при недостаточном контексте."""
    return GroundedAnswer(
        answer=INSUFFICIENT_CONTEXT_ANSWER,
        source_chunk_ids=[],
        insufficient_context=True,
    )


class Generator:
    """Генерирует ответы на основе найденного контекста."""

    def __init__(
        self,
        client: genai.Client,
        request_interval_seconds: float = DEFAULT_GENERATION_INTERVAL,
    ) -> None:
        if not math.isfinite(request_interval_seconds) or request_interval_seconds < 0:
            raise ValueError("Некорректный интервал запросов.")

        self._client = client
        self._request_interval_seconds = request_interval_seconds
        self._last_request_started: float | None = None

    def _wait_for_request(self) -> None:
        """Ожидает разрешённого времени следующего запроса."""
        if self._last_request_started is not None:
            elapsed = monotonic() - self._last_request_started
            remaining = self._request_interval_seconds - elapsed

            if remaining > 0:
                sleep(remaining)

        self._last_request_started = monotonic()

    def generate(
        self,
        question: str,
        chunks: list[RetrievedChunk],
    ) -> GroundedAnswer:
        """Генерирует и проверяет ответ с указанием источников."""
        prompt = build_user_prompt(question, chunks)

        if not chunks:
            return insufficient_answer()

        config = types.GenerateContentConfig(
            system_instruction=GROUNDED_SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_json_schema=GroundedAnswer.model_json_schema(),
        )

        self._wait_for_request()

        logger.info(
            "Generation: model=%s, context_chunks=%d",
            GENERATION_MODEL,
            len(chunks),
        )

        response = self._client.models.generate_content(
            model=GENERATION_MODEL,
            contents=prompt,
            config=config,
        )

        raw_answer = response.text

        if not raw_answer or not raw_answer.strip():
            raise ValueError("Gemini вернул пустой ответ.")

        result = GroundedAnswer.model_validate_json(raw_answer)

        if result.insufficient_context:
            return insufficient_answer()

        available_ids = {chunk.chunk_id for chunk in chunks}
        unknown_ids = set(result.source_chunk_ids) - available_ids

        if unknown_ids:
            raise ValueError(
                f"Ответ содержит неизвестные chunk_id: {sorted(unknown_ids)}"
            )

        return result

    def generate_without_context(self, question: str) -> str:
        """Генерирует обычный ответ LLM без retrieved context."""
        question = question.strip()

        if not question:
            raise ValueError("Вопрос не должен быть пустым.")

        self._wait_for_request()

        logger.info(
            "Generation without context: model=%s",
            GENERATION_MODEL,
        )

        response = self._client.models.generate_content(
            model=GENERATION_MODEL,
            contents=question,
            config=types.GenerateContentConfig(
                system_instruction=(
                    "Отвечай на языке вопроса, кратко и по существу. "
                    "Если не знаешь ответа, сообщи об этом."
                ),
            ),
        )

        raw_answer = response.text

        if not raw_answer or not raw_answer.strip():
            raise ValueError("Gemini вернул пустой ответ.")

        return raw_answer.strip()
