"""Semantic cache tests: hits, misses, and threshold behaviour."""

from app.cache import lookup, store_result
from app.embeddings import cosine, embed_text
from app.seed_data import EVAL_GROUPS, UNRELATED_QUESTIONS
from conftest import _ask, _ingest


def test_cache_hit_on_a_paraphrase(seeded_client):
    first = _ask(seeded_client, "What does a vector database do?")
    assert first["cache_hit"] is False
    second = _ask(seeded_client, "What does a vector database do for you?")
    assert second["cache_hit"] is True
    assert second["matched_question"] == "What does a vector database do?"
    assert second["similarity"] >= 0.85
    assert second["answer"] == first["answer"]
    assert second["cost_usd"] == 0.0
    assert second["routed_model"] is None


def test_cache_miss_on_an_unrelated_question(seeded_client):
    _ask(seeded_client, "What does a vector database do?")
    result = _ask(seeded_client, "How do I bake sourdough bread at home?")
    assert result["cache_hit"] is False
    assert result["matched_question"] is None


def test_cache_hit_is_faster_than_a_miss(seeded_client):
    _ask(seeded_client, "What does a vector database do?")
    hit = _ask(seeded_client, "What does a vector database do exactly?")
    assert hit["cache_hit"] is True
    assert hit["latency_ms"] < 100.0


def test_threshold_blocks_a_borderline_match(seeded_client):
    # A very high threshold only matches near identical questions.
    _ask(seeded_client, "What does a vector database do?")
    result = _ask(
        seeded_client,
        "What does a vector database do for you?",
        threshold=0.999,
    )
    assert result["cache_hit"] is False


def test_threshold_zero_matches_everything(seeded_client):
    _ask(seeded_client, "What does a vector database do?")
    result = _ask(
        seeded_client,
        "How do I bake sourdough bread at home?",
        threshold=0.0,
    )
    assert result["cache_hit"] is True


def test_all_eval_paraphrases_hit_and_unrelated_miss(seeded_client):
    for group in EVAL_GROUPS:
        _ask(seeded_client, group["original"])
        for paraphrase in group["paraphrases"]:
            result = _ask(seeded_client, paraphrase)
            assert result["cache_hit"] is True, paraphrase
    for question in UNRELATED_QUESTIONS:
        result = _ask(seeded_client, question)
        assert result["cache_hit"] is False, question


def test_lookup_returns_none_on_an_empty_cache(client):
    assert lookup("What does a vector database do?") is None


def test_cache_entry_round_trip(client):
    _ingest(client)
    entry = store_result(
        question="What do cats like?",
        answer="Cats like warm mats. [abc-0]",
        chunk_ids=["abc-0"],
        model="local",
        tier="simple",
        cost_usd=0.0,
        tokens_in=10,
        tokens_out=5,
        latency_ms=1.0,
    )
    found = lookup("What do cats like?")
    assert found is not None
    assert found["id"] == entry["id"]
    assert found["similarity"] == 1.0
    assert found["hits"] == 1


def test_paraphrase_similarity_above_threshold_for_eval_groups():
    for group in EVAL_GROUPS:
        original = embed_text(group["original"])
        for paraphrase in group["paraphrases"]:
            sim = cosine(original, embed_text(paraphrase))
            assert sim >= 0.85, (paraphrase, sim)
    for group in EVAL_GROUPS:
        original = embed_text(group["original"])
        for unrelated in UNRELATED_QUESTIONS:
            sim = cosine(original, embed_text(unrelated))
            assert sim < 0.85, (unrelated, sim)
