from __future__ import annotations

import pytest

from rag_crucible.providers import AT_THE_LIMIT, Usage, estimate_tokens
from rag_crucible.providers.base import why_stopped
from rag_crucible.providers.local import _finish, _sampling


def test_usage_adds_input_and_output_tokens() -> None:
    assert Usage(input_tokens=2, output_tokens=3) + Usage(input_tokens=5, output_tokens=7) == Usage(
        input_tokens=7, output_tokens=10
    )


def test_estimate_tokens_has_a_minimum_and_uses_character_ratio() -> None:
    assert estimate_tokens("") == 1
    assert estimate_tokens("12345678") == 2


@pytest.mark.parametrize(
    ("said", "why"),
    [
        ("length", AT_THE_LIMIT),
        ("MAX_TOKENS", AT_THE_LIMIT),
        ("max_tokens", AT_THE_LIMIT),
        # Any other word is the provider's own.
        ("stop", "stop"),
        ("COMPLETE", "COMPLETE"),
        ("content_filter", "content_filter"),
        ("", "stop"),
        (None, "stop"),
    ],
)
def test_a_token_limit_reads_the_same_whatever_the_provider_calls_it(
    said: str | None, why: str
) -> None:
    assert why_stopped(said) == why


def test_a_local_model_whose_last_allowed_token_is_its_end_finished() -> None:
    assert _finish([5, 6, 7], 3, 9) == AT_THE_LIMIT
    assert _finish([5, 6, 9], 3, 9) == "stop"
    assert _finish([5, 6, 9], 3, [8, 9]) == "stop"  # as a model with two end tokens
    assert _finish([5, 6, 9], 3, None) == AT_THE_LIMIT
    assert _finish([5, 9], 3, 9) == "stop"


def test_a_local_model_with_no_temperature_set_keeps_its_own_way_of_sampling() -> None:
    assert _sampling(0.0) == {"do_sample": False}
    assert _sampling(0.7) == {"do_sample": True, "temperature": 0.7}
    assert _sampling(None) == {}
