"""R_ORDER says what was seen under each ranking variant (RFC §4.2 rule 3,
§4.3), and its remedy is one that clears it there."""

from __future__ import annotations

from rag_crucible.targets import reasons
from rag_crucible.targets.attribution import scores_rise
from rag_crucible.targets.base import Passage


def _scored(*scores: float | None) -> list[Passage]:
    return [Passage(text="x", doc_id=None, source=None, score=s) for s in scores]


def test_r_order_under_ranking_context_is_the_rfc_text_verbatim() -> None:
    assert reasons.r_order("ranking=context") == (
        "the passages in ranking=context carry no score on every passage, or their scores are "
        "not in descending order, so their order is not a ranking; context_recall is measured "
        "instead; return scores, or the ranking as Response.retrieved"
    )


def test_r_order_under_ranking_retrieved_names_what_was_seen_and_a_remedy_that_clears_it() -> None:
    # Under ranking=retrieved list order is the rank, and R_ORDER fires only
    # where every passage is scored and a score rises.
    assert scores_rise(_scored(0.1, 0.9))
    assert not scores_rise(_scored(0.9, 0.1))  # best first, scores falling
    assert not scores_rise(_scored(None, None))  # no scores: list order is the rank
    reason = reasons.r_order_retrieved(3, 56)
    assert reason == (
        "on 3 of 56 responses every passage in ranking=retrieved carries a score and a score "
        "rises down the list, so the list contradicts its own order and is not a ranking; "
        "return the list best first with scores that never rise (higher is better: a "
        "similarity, not a distance), or without scores so that list order is the rank"
    )
    # Not a cause that cannot apply there, nor a remedy the target has followed.
    assert "no score" not in reason
    assert "return scores" not in reason
    assert "Response.retrieved" not in reason


def test_a_rate_with_nothing_to_score_says_whether_calls_failed_or_answers_were_empty() -> None:
    down = "TargetDown: down"
    nothing = reasons.empty_answer("why", external=False)
    aside = "2 more in its scope were not eligible (n_excluded);"
    assert reasons.r_err(3, down) == (
        f"all 3 target calls in this metric's scope failed; first: {down}"
    )
    assert reasons.r_err(3, down, 2) == (
        f"all 3 target calls this metric could score failed; {aside} first: {down}"
    )
    assert reasons.r_err(3, nothing, empty=3) == (
        f"no answer in this metric's scope had any text (3 units); first: {nothing}"
    )
    assert reasons.r_err(1, nothing, 2, 1) == (
        f"no answer this metric could score had any text (1 unit); {aside} first: {nothing}"
    )
    assert reasons.r_err(3, down, empty=1) == (
        f"all 3 target calls in this metric's scope failed or returned no text; first: {down}"
    )


def test_an_empty_answer_s_message_is_told_from_a_failed_call_s() -> None:
    for external in (False, True):
        one = reasons.empty_answer("why", external=external)
        assert reasons.says_empty(one) and not reasons.never_asked(one)
    stopped = reasons.none_so_far(10, "why")
    assert reasons.says_empty(stopped) and reasons.never_asked(stopped)
    assert not reasons.says_empty("ValueError: the answer had no text")
    assert reasons.none_at_all(1, "why") == "the only answer had no text: why"
    assert reasons.none_at_all(9, "why") == "none of the 9 answers had any text: why"
