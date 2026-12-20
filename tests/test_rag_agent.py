import json
from unittest.mock import Mock, patch

import pytest
from fastapi import HTTPException

from app.config import settings
from app.rag import run_chat_rag
from app.rag_agent import (
    RagAgentState,
    _extract_citations,
    _parse_evidence_assessment,
    _retrieve_node,
    _validate_citations,
    _validation_citation_node,
    run_corrective_rag,
)
from app.schemas import ChatRagRequest, ChatRagResponse


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("No citations.", []),
        ("Fact [doc_a:chunk_0].", ["doc_a:chunk_0"]),
        ("[resume-v2.pdf:chunk_12]", ["resume-v2.pdf:chunk_12"]),
        ("[doc_a:chunk_0] [doc_a:chunk_0]", ["doc_a:chunk_0", "doc_a:chunk_0"]),
        ("Plain doc_a:chunk_0", []),
        ("[doc_b:chunk_2] [doc_a:chunk_0]", ["doc_b:chunk_2", "doc_a:chunk_0"]),
        ("[invented:chunk_99]", ["invented:chunk_99"]),
    ],
    ids=["absent", "single", "id_characters", "duplicates", "unbracketed", "order", "unknown"],
)
def test_extract_citations(answer, expected):
    assert _extract_citations(answer) == expected


@pytest.mark.parametrize(
    ("citations", "used_hits", "expected"),
    [
        (
            ["doc_a:chunk_0"],
            [{"metadata": {"doc_id": "doc_a", "chunk_index": 0}}],
            (["doc_a:chunk_0"], []),
        ),
        (
            ["fake:chunk_9"],
            [{"metadata": {"doc_id": "doc_a", "chunk_index": 0}}],
            ([], ["fake:chunk_9"]),
        ),
        (
            [
                "fake:chunk_9",
                "doc_b:chunk_2",
                "doc_a:chunk_0",
                "fake:chunk_9",
                "doc_b:chunk_2",
                "other:chunk_1",
                "other:chunk_1",
            ],
            [
                {"metadata": {"doc_id": "doc_a", "chunk_index": 0}},
                {"metadata": {"doc_id": "doc_b", "chunk_index": 2}},
            ],
            (["doc_b:chunk_2", "doc_a:chunk_0"], ["fake:chunk_9", "other:chunk_1"]),
        ),
        ([], [{"metadata": {"doc_id": "doc_a", "chunk_index": 0}}], ([], [])),
        (["doc_a:chunk_0"], [], ([], ["doc_a:chunk_0"])),
        (
            ["doc_a:chunk_1"],
            [{"metadata": {"doc_id": "doc_a", "chunk_index": 0}}],
            ([], ["doc_a:chunk_1"]),
        ),
    ],
    ids=["valid", "invented", "deduplicate_and_order", "absent", "no_context", "wrong_chunk"],
)
def test_validate_citations(citations, used_hits, expected):
    assert _validate_citations(citations, used_hits) == expected


@pytest.mark.parametrize("doc_id", [None, "doc_a"])
@pytest.mark.parametrize("debug", [False, True])
def test_graph_answers_with_scoped_capped_retrieval(doc_id, debug):
    hit = {
        "id": "doc_a_0",
        "text": "The service uses Milvus for vector search.",
        "score": settings.score_threshold + 0.01,
        "embedding": [0.1, 0.2],
        "metadata": {"doc_id": "doc_a", "chunk_index": 0},
    }
    req = ChatRagRequest(
        question="  Which database is used?  ",
        top_k=settings.max_top_k + 1,
        doc_id=doc_id,
        debug=debug,
    )
    store, embedder, model, tokenizer = Mock(), Mock(), Mock(), Mock()
    answer = "Milvus [doc_a:chunk_0]"
    with (
        patch("app.rag_agent.retrieve_unique_hits", return_value=[hit]) as retrieve,
        patch(
            "app.rag_agent.generate_text",
            side_effect=['{"sufficient": true, "reason": "Supported"}', answer],
        ) as generate,
    ):
        response = run_corrective_rag(req, store, embedder, model, tokenizer)

    retrieve.assert_called_once_with(
        question="Which database is used?",
        effective_top_k=settings.max_top_k,
        store=store,
        embedder=embedder,
        doc_id=doc_id,
    )
    assert generate.call_count == 2
    assert "Which database is used?" in generate.call_args.args[0]
    assert hit["text"] in generate.call_args.args[0]
    assert generate.call_args.kwargs == {"tokenizer": tokenizer, "model": model}
    assert response.answer == answer
    assert response.retrieved_count == 1
    assert len(response.sources) == 1
    assert response.sources[0].citation == "doc_a:chunk_0"
    assert response.sources[0].text == (hit["text"] if debug else None)

    with (
        patch("app.rag.retrieve_unique_hits", return_value=[hit]),
        patch("app.rag.generate_text", return_value=answer),
    ):
        baseline = run_chat_rag(req, store, embedder, model, tokenizer)
    assert response == baseline


@pytest.mark.parametrize(
    ("hits", "message"),
    [
        ([], "No relevant context found. Please ingest documents first."),
        (
            [
                {
                    "id": "doc_a_0",
                    "text": "The frontend uses React.",
                    "score": settings.score_threshold - 0.01,
                    "metadata": {"doc_id": "doc_a", "chunk_index": 0},
                }
            ],
            "No sufficiently relevant information was found in the indexed documents.",
        ),
    ],
    ids=["no_hits", "low_confidence"],
)
def test_graph_refuses_without_answer_generation(hits, message):
    req = ChatRagRequest(question="Which database is used?")
    dependencies = [Mock() for _ in range(4)]
    with (
        patch("app.rag_agent.retrieve_unique_hits", return_value=hits) as retrieve,
        patch(
            "app.rag_agent.generate_text",
            side_effect=(
                ['{"sufficient": false, "reason": "No database evidence"}', ""] if hits else [""]
            ),
        ) as generate,
    ):
        response = run_corrective_rag(req, *dependencies)

    retrieve.assert_called_once()
    assert generate.call_count == (2 if hits else 1)  # Optional grading, then blank rewrite.
    assert generate.call_args.kwargs["max_new_tokens"] == 80
    assert response.answer == message
    assert response.sources == []
    assert response.retrieved_count == 0

    with (
        patch("app.rag.retrieve_unique_hits", return_value=hits),
        patch("app.rag.generate_text"),
    ):
        baseline = run_chat_rag(req, *dependencies)
    assert response == baseline


def test_graph_rejects_blank_question_before_retrieval():
    req = ChatRagRequest(question="   ")
    with (
        patch("app.rag_agent.retrieve_unique_hits") as retrieve,
        patch("app.rag_agent.generate_text") as generate,
    ):
        with pytest.raises(HTTPException) as exc:
            run_corrective_rag(req, Mock(), Mock(), Mock(), Mock())

    assert exc.value.status_code == 400
    assert exc.value.detail == "question must not be blank"
    retrieve.assert_not_called()
    generate.assert_not_called()


def make_hit(text, score=None):
    return {
        "id": "doc_a_0",
        "text": text,
        "score": settings.score_threshold + 0.01 if score is None else score,
        "embedding": [0.1, 0.2],
        "metadata": {"doc_id": "doc_a", "chunk_index": 0},
    }


def test_retry_succeeds_and_preserves_original_question_and_scope():
    question = "Which database is used?"
    rewritten = "service vector database storage"
    hit = make_hit("Milvus stores vectors.")
    req = ChatRagRequest(question=question, doc_id="doc_a", top_k=settings.max_top_k + 1)
    with (
        patch("app.rag_agent.retrieve_unique_hits", side_effect=[[], [hit]]) as retrieve,
        patch(
            "app.rag_agent.generate_text",
            side_effect=[
                rewritten,
                '{"sufficient": true, "reason": "Supported"}',
                "Milvus [doc_a:chunk_0]",
            ],
        ) as generate,
    ):
        response = run_corrective_rag(req, Mock(), Mock(), Mock(), Mock())

    assert retrieve.call_count == 2
    assert [c.kwargs["question"] for c in retrieve.call_args_list] == [question, rewritten]
    for call in retrieve.call_args_list:
        assert call.kwargs["doc_id"] == "doc_a"
        assert call.kwargs["effective_top_k"] == settings.max_top_k
    assessment_prompt = generate.call_args_list[1].args[0]
    answer_prompt = generate.call_args_list[2].args[0]
    assert f"Original question:\n{question}" in assessment_prompt
    assert f"Question:\n{question}" in answer_prompt
    assert response.answer == "Milvus [doc_a:chunk_0]"
    assert [source.citation for source in response.sources] == ["doc_a:chunk_0"]


@pytest.mark.parametrize("rewrite", ["", "Which database is used?"])
def test_blank_or_unchanged_rewrite_stops_without_second_search(rewrite):
    with (
        patch("app.rag_agent.retrieve_unique_hits", return_value=[]) as retrieve,
        patch("app.rag_agent.generate_text", return_value=rewrite) as generate,
    ):
        response = run_corrective_rag(
            ChatRagRequest(question="Which database is used?"), Mock(), Mock(), Mock(), Mock()
        )
    retrieve.assert_called_once()
    generate.assert_called_once()
    assert response.sources == []
    assert response.retrieved_count == 0


@pytest.mark.parametrize(
    "second_hits",
    [[], [make_hit("The frontend uses React.", score=settings.score_threshold - 0.01)]],
)
def test_two_failed_searches_refuse_without_third_attempt(second_hits):
    with (
        patch("app.rag_agent.retrieve_unique_hits", side_effect=[[], second_hits]) as retrieve,
        patch(
            "app.rag_agent.generate_text",
            side_effect=(
                ["database storage", '{"sufficient": false, "reason": "No database evidence"}']
                if second_hits
                else ["database storage"]
            ),
        ) as generate,
    ):
        response = run_corrective_rag(
            ChatRagRequest(question="Which database is used?"), Mock(), Mock(), Mock(), Mock()
        )
    assert retrieve.call_count == 2
    assert generate.call_count == (2 if second_hits else 1)  # One rewrite, optional grading.
    assert response.sources == []
    assert response.retrieved_count == 0


def test_high_scoring_drifted_retry_is_rejected_against_original_question():
    question = "Which database is used?"
    unrelated = make_hit("The frontend uses React.", score=0.99)
    with (
        patch("app.rag_agent.retrieve_unique_hits", side_effect=[[], [unrelated]]) as retrieve,
        patch(
            "app.rag_agent.generate_text",
            side_effect=[
                "frontend framework",
                '{"sufficient": false, "reason": "No database evidence"}',
            ],
        ) as generate,
    ):
        response = run_corrective_rag(
            ChatRagRequest(question=question), Mock(), Mock(), Mock(), Mock()
        )
    assert retrieve.call_count == 2
    assert generate.call_count == 2  # Rewrite + grading only.
    assert f"Original question:\n{question}" in generate.call_args.args[0]
    assert unrelated["text"] in generate.call_args.args[0]
    assert response.answer == (
        "No sufficiently relevant information was found in the indexed documents."
    )
    assert response.sources == []


@pytest.mark.parametrize("raw", ["not JSON", "{}", '{"sufficient": true}'])
def test_invalid_grading_cannot_authorize_answer(raw):
    with (
        patch("app.rag_agent.retrieve_unique_hits", return_value=[make_hit("Database notes")]),
        patch("app.rag_agent.generate_text", side_effect=[raw, ""]) as generate,
    ):
        response = run_corrective_rag(
            ChatRagRequest(question="Which database is used?"), Mock(), Mock(), Mock(), Mock()
        )
    assert generate.call_count == 2  # Failed grading then blank rewrite, never an answer.
    assert response.sources == []
    assert "No sufficiently relevant" in response.answer


@pytest.mark.parametrize("attempt", [2, 3])
def test_retrieval_guard_blocks_calls_after_limit(attempt):
    state: RagAgentState = {
        "original_question": "Which database is used?",
        "retrieval_question": "Which database is used?",
        "doc_id": None,
        "top_k": 3,
        "retrieval_attempt": attempt,
        "store": Mock(),
        "embedder": Mock(),
        "model": Mock(),
        "tokenizer": Mock(),
        "debug": False,
    }
    with patch("app.rag_agent.retrieve_unique_hits") as retrieve:
        with pytest.raises(RuntimeError, match="Maximum of two retrieval attempts exceeded"):
            _retrieve_node(state)
    retrieve.assert_not_called()


@pytest.mark.parametrize("sufficient", [True, False])
def test_parse_valid_assessment(sufficient):
    result = _parse_evidence_assessment(
        json.dumps({"sufficient": sufficient, "reason": "Evidence checked"})
    )
    assert result.sufficient is sufficient
    assert result.reason == "Evidence checked"


def test_extract_citations_keeps_malformed_labels_for_validation():
    answer = "Fact [doc_a:chunk_0]. Unsupported [fake:chunk_xyz]. [Python]"
    assert _extract_citations(answer) == ["doc_a:chunk_0", "fake:chunk_xyz"]


@pytest.mark.parametrize(
    "answer",
    [
        "Milvus [doc_a:chunk_0]. Unsupported [fake:chunk_xyz].",
        "Milvus [doc_a:chunk_0]. Unsupported [fake:chunk_9].",
        "Milvus is used.",
        "I don't know based on the provided context.",
    ],
    ids=["malformed", "fabricated", "missing", "existing_refusal"],
)
def test_validation_node_refuses_unverifiable_answers(answer):
    state: RagAgentState = {
        "original_question": "Which database is used?",
        "retrieval_question": "Which database is used?",
        "doc_id": None,
        "top_k": 3,
        "retrieval_attempt": 1,
        "store": Mock(),
        "embedder": Mock(),
        "model": Mock(),
        "tokenizer": Mock(),
        "debug": False,
        "used_hits": [make_hit("Milvus stores vectors.")],
        "response": ChatRagResponse(answer=answer, sources=[], retrieved_count=1),
    }
    response = _validation_citation_node(state)["response"]
    assert response.answer == "I don't know based on the provided context."
    assert response.sources == []
    assert response.retrieved_count == 0


@pytest.mark.parametrize("debug", [False, True])
def test_validation_node_returns_only_cited_context_sources(debug):
    cited = make_hit("Milvus stores vectors.")
    uncited = {
        **make_hit("The frontend uses React."),
        "id": "doc_a_1",
        "metadata": {"doc_id": "doc_a", "chunk_index": 1},
    }
    answer = "Milvus [doc_a:chunk_0] [doc_a:chunk_0]."
    state: RagAgentState = {
        "original_question": "Which database is used?",
        "retrieval_question": "Which database is used?",
        "doc_id": None,
        "top_k": 3,
        "retrieval_attempt": 1,
        "store": Mock(),
        "embedder": Mock(),
        "model": Mock(),
        "tokenizer": Mock(),
        "debug": debug,
        "used_hits": [cited, uncited],
        "response": ChatRagResponse(answer=answer, sources=[], retrieved_count=2),
    }
    response = _validation_citation_node(state)["response"]
    assert response.answer == answer
    assert [source.citation for source in response.sources] == ["doc_a:chunk_0"]
    assert response.sources[0].text == (cited["text"] if debug else None)
