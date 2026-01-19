from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams,
    Distance,
    PointStruct,
    Filter,
    FieldCondition,
    MatchValue,
    PointsSelector,
    Prefetch,
)


class VectorDB:
    def __init__(
        self,
        collection_name="documents",
        vector_size=384,
        host="localhost",
        port=6333,
    ):
        self.client = QdrantClient(host=host, port=port)
        self.collection_name = collection_name
        self.vector_size = vector_size
        self._ensure_collection()

    # --------------------------------------------------
    # COLLECTION MANAGEMENT
    # --------------------------------------------------
    def _ensure_collection(self):
        collections = [
            c.name for c in self.client.get_collections().collections
        ]

        if self.collection_name not in collections:
            self.client.create_collection(
                collection_name=self.collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

    def reset_collection(self):
        self.client.recreate_collection(
            collection_name=self.collection_name,
            vectors_config=VectorParams(
                size=self.vector_size,
                distance=Distance.COSINE,
            ),
        )

    # --------------------------------------------------
    # UPSERT
    # --------------------------------------------------
    def upsert(self, ids, vectors, payloads):
        if not vectors:
            return

        if len(vectors[0]) != self.vector_size:
            raise ValueError(
                f"Vector size mismatch: expected {self.vector_size}, "
                f"got {len(vectors[0])}"
            )

        points = [
            PointStruct(id=i, vector=v, payload=p)
            for i, v, p in zip(ids, vectors, payloads)
        ]

        self.client.upsert(
            collection_name=self.collection_name,
            points=points,
        )

    # --------------------------------------------------
    # SEARCH (Qdrant 1.16+ CORRECT)
    # --------------------------------------------------
    def search(self, query_vector, top_k=5, file_id: int | None = None):
        if len(query_vector) != self.vector_size:
            raise ValueError(
                f"Query vector size mismatch: expected {self.vector_size}, "
                f"got {len(query_vector)}"
            )

        prefetch = None
        if file_id is not None:
            prefetch = [
                Prefetch(
                    filter=Filter(
                        must=[
                            FieldCondition(
                                key="file_id",
                                match=MatchValue(value=file_id),
                            )
                        ]
                    ),
                    limit=top_k,
                )
            ]

        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector,
            prefetch=prefetch,
            limit=top_k,
            with_payload=True,
        )

        contexts = []
        sources = []

        for point in response.points:
            payload = point.payload or {}
            contexts.append(payload.get("text", ""))
            sources.append(payload.get("source", ""))

        return contexts, sources

    # --------------------------------------------------
    # DELETE BY FILE ID
    # --------------------------------------------------
    def delete(self, file_id_or_filter):
        """
        Deletes all points matching the given file_id.
        Accepts:
          - int (file_id)
          - dict {"file_id": ...}
        """

        if isinstance(file_id_or_filter, int):
            file_id = file_id_or_filter
        elif isinstance(file_id_or_filter, dict) and "file_id" in file_id_or_filter:
            file_id = file_id_or_filter["file_id"]
        else:
            return

        self.client.delete(
            collection_name=self.collection_name,
            points_selector=PointsSelector(
                filter=Filter(
                    must=[
                        FieldCondition(
                            key="file_id",
                            match=MatchValue(value=file_id),
                        )
                    ]
                )
            ),
        )
