from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from app.config import settings
from app.main import app

client = TestClient(app)


def test_get_documents():
    with patch("app.store.milvus_store.store.list_docs") as moc_list:
        moc_list.return_value = [{"doc_id": "test_doc", "chunk_count": 5}]
        response = client.get("/documents")
        assert response.status_code == 200
        assert response.json() == [{"doc_id": "test_doc", "chunk_count": 5}]


def test_delete_doc():
    with patch("app.store.milvus_store.store.delete_doc") as moc_val:
        moc_val.return_value = True
        response = client.delete("/documents/test_doc")
        assert response.status_code == 200
        assert response.json() == {"message": "document test_doc deleted successfully"}


def test_delete_doc_fail():
    with patch("app.store.milvus_store.store.delete_doc") as moc_val:
        moc_val.return_value = False
        response = client.delete("/documents/test_doc")
        assert response.status_code == 404
        assert response.json() == {"detail": "Document test_doc not found"}


def test_clear_documents():
    with patch("app.store.milvus_store.store.clear"):
        response = client.post("/documents/clear")
        assert response.status_code == 200
        assert response.json() == {"message": "documents have been cleared successfully"}


def test_ingest_text():
    with patch("app.main.run_ingest") as moc_dict:
        moc_dict.return_value = {"doc_id": "test_doc", "chunks_added": 5, "total_chunks": 5}
        response = client.post("/ingest_text", json={"doc_id": "test_doc", "text": "test"})
        assert response.status_code == 200
        assert response.json() == {"doc_id": "test_doc", "chunks_added": 5, "total_chunks": 5}


def test_ingest_text_fail():
    with patch("app.main.run_ingest") as moc_dict:
        moc_dict.side_effect = HTTPException(status_code=400, detail="doc_id must not be blank")
        response = client.post("/ingest_text", json={"doc_id": "", "text": "test"})
        assert response.status_code == 400
        assert response.json() == {"detail": "doc_id must not be blank"}


def test_chat_rag():
    with (
        patch.object(settings, "rag_corrective_enabled", False),
        patch("app.main.run_chat_rag") as moc_dict,
    ):
        moc_dict.return_value = {"answer": "test_ans", "sources": [], "retrieved_count": 5}
        response = client.post(
            "/chat_rag", json={"question": "test_question", "top_k": 3, "debug": False}
        )
        assert response.status_code == 200
        assert response.json() == {"answer": "test_ans", "sources": [], "retrieved_count": 5}


@pytest.mark.parametrize("corrective_enabled", [False, True], ids=["baseline", "corrective"])
def test_chat_rag_selects_runner_from_server_flag(corrective_enabled):
    expected = {"answer": "Grounded answer", "sources": [], "retrieved_count": 0}
    with (
        patch.object(settings, "rag_corrective_enabled", corrective_enabled),
        patch("app.main.run_chat_rag") as baseline,
        patch("app.main.run_corrective_rag") as corrective,
    ):
        selected = corrective if corrective_enabled else baseline
        unselected = baseline if corrective_enabled else corrective
        selected.return_value = expected

        response = client.post(
            "/chat_rag",
            json={"question": "Compare evidence", "doc_id": "doc_a", "top_k": 3},
        )

    assert response.status_code == 200
    assert response.json() == expected
    selected.assert_called_once()
    unselected.assert_not_called()
    forwarded_request = selected.call_args.args[0]
    assert forwarded_request.question == "Compare evidence"
    assert forwarded_request.doc_id == "doc_a"
    assert forwarded_request.top_k == 3


def test_ingest_file():
    with patch("app.main.run_ingest") as moc_dict:
        moc_dict.return_value = {
            "doc_id": "test_doc",
            "chunks_added": 1,
            "total_chunks": 1,
        }
        response = client.post(
            "/ingest_file",
            data={"doc_id": "test_doc"},
            files={"file": ("test.md", b"# Hello\nThis is markdown.", "text/markdown")},
        )

        assert response.status_code == 200
        assert response.json()["doc_id"] == "test_doc"


def test_chat_llm():
    with patch("app.main.generate_text") as moc_gen:
        moc_gen.return_value = "hello world"
        response = client.post("/chat", json={"prompt": "hello"})
        assert response.status_code == 200
        assert response.json() == {"answer": "hello world"}


@pytest.mark.parametrize(
    "invalid_doc_id",
    ["invalid doc id", 'doc"1', "a" * (settings.doc_id_max_length + 1), ""],
)
def test_chat_rag_rejects_invalid_doc_id(invalid_doc_id):
    with patch("app.main.run_chat_rag") as mock_run:
        response = client.post(
            "/chat_rag",
            json={
                "question": "test_question",
                "top_k": 3,
                "debug": False,
                "doc_id": invalid_doc_id,
            },
        )
        assert response.status_code == 422
        assert "detail" in response.json()
        mock_run.assert_not_called()
