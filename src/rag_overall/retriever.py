from weaviate import WeaviateClient
from weaviate.classes.query import MetadataQuery

from rag_overall.embedder import Embedder
from rag_overall.schemas import RetrievedChunk
from rag_overall.weaviate_store import COLLECTION_NAME


def retrieve(
    client: WeaviateClient,
    embedder: Embedder,
    query: str,
    top_k: int = 3,
) -> list[RetrievedChunk]:
    """Находит наиболее близкие к запросу чанки."""
    query = query.strip()

    if not query:
        raise ValueError("Поисковый запрос не должен быть пустым.")

    if top_k <= 0:
        raise ValueError("top_k должен быть больше нуля.")

    query_vector = embedder.embed_text(
        query,
        task_type="RETRIEVAL_QUERY",
    )

    collection = client.collections.use(COLLECTION_NAME)

    response = collection.query.near_vector(
        near_vector=query_vector,
        target_vector="default",
        limit=top_k,
        return_metadata=MetadataQuery(distance=True),
    )

    results: list[RetrievedChunk] = []

    for obj in response.objects:
        distance = obj.metadata.distance

        if distance is None:
            raise ValueError("Weaviate не вернул distance.")

        results.append(
            RetrievedChunk.model_validate(
                {
                    **obj.properties,
                    "distance": distance,
                }
            )
        )

    return results
