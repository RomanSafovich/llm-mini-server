from unittest.mock import Mock

import pytest

from app.store.milvus_store import MilvusVectorStore


def test_search_omits_filter_when_none():
    store = MilvusVectorStore()
    store.client = Mock()
    store.collection_name = "test_collection"
    store.client.search.return_value = [[]]
    store.search([0.1, 0.2], top_k=3, filters=None)
    search_kwargs = store.client.search.call_args.kwargs
    assert "filter" not in search_kwargs


def test_search_includes_filter_when_provided():
    store = MilvusVectorStore()
    store.client = Mock()
    store.collection_name = "test_collection"
    store.client.search.return_value = [[]]

    filter_expr = 'doc_id == "doc_1"'

    store.search(
        [0.1, 0.2],
        top_k=3,
        filters=filter_expr,
    )

    search_kwargs = store.client.search.call_args.kwargs

    assert search_kwargs["filter"] == filter_expr


def test_close_closes_client_and_resets_state():
    store = MilvusVectorStore()
    client = Mock()
    store.client = client
    store.loaded = True

    store.close()

    client.close.assert_called_once_with()
    assert store.client is None
    assert store.loaded is False


def test_close_is_safe_when_called_twice():
    store = MilvusVectorStore()
    client = Mock()
    store.client = client
    store.loaded = True

    store.close()
    store.close()

    client.close.assert_called_once_with()
    assert store.client is None
    assert store.loaded is False


def test_require_client_rejects_missing_client():
    store = MilvusVectorStore()
    store.client = None

    with pytest.raises(RuntimeError, match="^Milvus store is not initialized$"):
        store._require_client()
