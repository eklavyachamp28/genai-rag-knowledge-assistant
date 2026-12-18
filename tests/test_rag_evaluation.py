from rag_evaluation import evaluate_retrieval, lexical_groundedness


def test_retrieval_metrics():
    metrics = evaluate_retrieval([
        {"retrieved": ["a", "b"], "relevant": ["b"]},
        {"retrieved": ["c", "d"], "relevant": ["c"]},
    ], k=2)
    assert metrics["recall_at_k"] == 1.0
    assert metrics["mrr_at_k"] == 0.75


def test_groundedness_proxy():
    assert lexical_groundedness("claim accepted", ["claim accepted today"]) == 1.0


def test_duplicate_hits_do_not_consume_rank_slots():
    metrics = evaluate_retrieval(
        [{"retrieved": ["a", "a", "b"], "relevant": ["a", "b"]}], k=2
    )
    assert metrics["recall_at_k"] == 1.0
    assert metrics["precision_at_k"] == 1.0
    assert metrics["ndcg_at_k"] == 1.0


def test_precision_counts_unfilled_result_slots():
    metrics = evaluate_retrieval(
        [{"retrieved": ["source"], "relevant": ["source"]}], k=4
    )
    assert metrics["precision_at_k"] == 0.25
    assert metrics["recall_at_k"] == 1.0


def test_metrics_when_no_source_is_relevant():
    metrics = evaluate_retrieval([{"retrieved": ["a"], "relevant": []}], k=2)
    assert metrics == {
        "recall_at_k": 1.0,
        "mrr_at_k": 0.0,
        "precision_at_k": 0.0,
        "ndcg_at_k": 0.0,
    }


def test_reciprocal_rank_ignores_relevant_sources_beyond_cutoff():
    case = {"retrieved": ["unrelated", "relevant"], "relevant": ["relevant"]}
    assert evaluate_retrieval([case], k=1)["mrr_at_k"] == 0.0
    assert evaluate_retrieval([case], k=2)["mrr_at_k"] == 0.5


def test_ndcg_penalizes_a_relevant_source_at_rank_two():
    import math

    case = {"retrieved": ["unrelated", "relevant"], "relevant": ["relevant"]}
    assert evaluate_retrieval([case], k=2)["ndcg_at_k"] == 1 / math.log2(3)
