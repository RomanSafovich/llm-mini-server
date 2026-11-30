from collections import Counter
from typing import Self

from pymilvus import DataType, MilvusClient

from app.config import settings
from app.logger import logger

from .base import VectorStore


class MilvusVectorStore(VectorStore):
    _instance = None

    def __new__(cls) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance.uri = None
            cls._instance.collection_name = None
            cls._instance.embedding_dim = None
            cls._instance.client = None
            cls._instance.loaded = False
        return cls._instance

    def load_milvus_store(
        self,
        uri=settings.milvus_uri,
        collection_name: str = settings.collection_name,
        embedding_dim=settings.embedding_dim,
    ):
        if self.loaded:
            return
        self.uri = uri
        self.collection_name = collection_name
        self.embedding_dim = embedding_dim
        self.client = MilvusClient(uri=self.uri)
        index_params = self.client.prepare_index_params()
        index_params.add_index(
            field_name="embedding",
            metric_type="COSINE",
            index_type="IVF_FLAT",
            index_name="vector_index",
            params={"nlist": 128},
        )

        if not self.client.has_collection(self.collection_name):
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=False)
            schema.add_field("id", DataType.VARCHAR, max_length=256, is_primary=True)
            schema.add_field("chunk_text", DataType.VARCHAR, max_length=8192)
            schema.add_field("embedding", DataType.FLOAT_VECTOR, dim=self.embedding_dim)
            schema.add_field("doc_id", DataType.VARCHAR, max_length=settings.doc_id_max_length)
            schema.add_field("chunk_index", DataType.INT64)

            self.client.create_collection(
                collection_name=self.collection_name,
                index_params=index_params,
                schema=schema,
            )

        self.client.load_collection(collection_name=self.collection_name)
        self.loaded = True

    def _require_client(self) -> MilvusClient:
        if self.client is None:
            raise RuntimeError("Milvus store is not initialized")

        return self.client

    def _validate_item(self, item):
        if not isinstance(item, dict):
            raise TypeError(f"item must be dict, got {type(item).__name__}")

        required = {"id", "text", "embedding", "metadata"}
        missing = required - set(item.keys())
        if missing:
            raise ValueError(f"Missing required keys: {sorted(missing)}")

    def upsert(self, items: list[dict]):
        rows = []
        if not isinstance(items, list):
            raise TypeError(f"items must be list, got {type(items).__name__}")

        for item in items:
            self._validate_item(item)
            row = {
                "id": item["id"],
                "chunk_text": item["text"],
                "embedding": item["embedding"],
                "doc_id": item["metadata"]["doc_id"],
                "chunk_index": item["metadata"]["chunk_index"],
            }
            rows.append(row)

        client = self._require_client()
        client.upsert(collection_name=self.collection_name, data=rows)

    def search(self, query_embedding: list[float], top_k: int, filters=None) -> list[dict]:
        scored_items = []

        if top_k <= 0:
            raise ValueError("top_k must be a positive number")

        search_args = {
            "collection_name": self.collection_name,
            "anns_field": "embedding",
            "data": [query_embedding],
            "limit": top_k,
            "output_fields": ["chunk_text", "doc_id", "chunk_index", "embedding"],
            "search_params": {"metric_type": "COSINE"},
        }
        if filters is not None:
            search_args["filter"] = filters

        client = self._require_client()
        res = client.search(**search_args)

        for hits in res:
            for hit in hits:
                scored_items.append(
                    {
                        "id": hit["id"],
                        "text": hit["entity"]["chunk_text"],
                        "score": hit["distance"],
                        "embedding": hit["entity"]["embedding"],
                        "metadata": {
                            "doc_id": hit["entity"]["doc_id"],
                            "chunk_index": hit["entity"]["chunk_index"],
                        },
                    }
                )

        return scored_items

    def delete_doc(self, doc_id: str) -> bool:
        client = self._require_client()
        try:
            res = client.delete(
                collection_name=self.collection_name, filter=f'doc_id == "{doc_id}"'
            )

            deleted = res.get("delete_count", 0)
            return deleted > 0

        except Exception as e:
            logger.exception(f"Delete failed with error: {e}")
            return False

    def clear(self):
        client = self._require_client()
        client.truncate_collection(collection_name=self.collection_name)

    def list_docs(self) -> list[dict]:
        client = self._require_client()
        iterator = client.query_iterator(
            collection_name=self.collection_name,
            # filter="", # Get everything
            output_fields=["doc_id"],
            batch_size=100,
        )

        counts = Counter()
        try:
            while True:
                rows = iterator.next()
                if not rows:
                    break

                counts.update([row["doc_id"] for row in rows])

        finally:
            iterator.close()

        return [
            {"doc_id": doc_id, "chunk_count": chunk_count} for doc_id, chunk_count in counts.items()
        ]

    def count(self) -> int:
        client = self._require_client()
        count_res = client.query(
            collection_name=self.collection_name,
            output_fields=["count(*)"],
        )
        return count_res[0]["count(*)"]

    def close(self):
        if self.client is not None:
            self.client.close()
            self.client = None
            self.loaded = False


store = MilvusVectorStore()
