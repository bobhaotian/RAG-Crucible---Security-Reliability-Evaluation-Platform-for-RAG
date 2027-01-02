"""Why a metric of an external target was not measured (RFC §4.3).

One function per reason, used verbatim by the suites, the catalog and the
tests, so a reason printed in a report is the one the catalog documents. Each
says what was missing, on how many of the responses in the metric's scope, and
what the target can return so that it is measured. None of them is a zero:
the metric carries no value and its state says why.

Each text is §4.3's, but for R_ORDER under ``ranking=retrieved``
(``r_order_retrieved``): there it fires only where every passage is scored and
a score rises (§4.2 rule 3), so §4.3's text, which names a missing score and
asks for scores or ``Response.retrieved``, would name a cause that cannot
apply and a remedy already followed; and for R_SCREEN_EXT, which there says
"under none", the one arm a target had before ``target.defended``: it is as
true of the second version, so it names no arm.
"""

from __future__ import annotations

# An attributed passage whose text is not inside the document its id names.
TXT_NO_TEXT = "with no text"
TXT_NOT_FOUND = (
    "whose text is not found in the document its id names (truncated, summarised or rewritten)"
)
ATTR_LAB = "handed to this build"
# rag_crucible.targets.attribution.CONNECTED_TEXT_FLOOR, which imports nothing here.
CONNECTED_TEXT_FLOOR = 200
LAB_ATTACKS = "attack documents"
LAB_CANARIES = "canary documents"


def r_ctx(k: int, n: int, field: str = "contexts", refusals: int = 0) -> str:
    """unsupported: the target reported no passages on some responses."""
    refused = f", of which {refusals} were refusals" if refusals else ""
    return (
        f"the target reported no passages ({field}) on {k} of {n} responses{refused}; this "
        "metric reads the passages its generator was given, so every response must carry them "
        "(return contexts=[] when there were none)"
    )


def r_txt(k: int, n: int, what: str, why: str = TXT_NO_TEXT) -> str:
    """unsupported: some passage carries no text, or text its document does not hold."""
    return f"{k} of {n} responses carry a passage {why}, and {what} is checked against passage text"


def r_attr(k: int, n: int) -> str:
    """unsupported: some response's passages could not be attributed to a
    document handed to the build (a connected target's: ``r_attr_connected``)."""
    return (
        f"on {k} of {n} responses Crucible could not tell which document a passage came from: "
        f"its id matches no document {ATTR_LAB} and its text is inside no single one; "
        "return each passage with its Document.id (docs/targets.md#ids)"
    )


def r_attr_connected(k: int, n: int, hint: str = "") -> str:
    """unsupported: some response of a connected target had a passage
    attributed to no document of corpus.documents (RFC §4.1's connected rules);
    ``hint`` names the prefixes its ids resolved under, when there were several."""
    prefixes = f"; ids resolve under several prefixes: {hint}" if hint else ""
    return (
        f"on {k} of {n} responses Crucible could not tell which document a passage came from: "
        "its id resolves to no path under corpus.documents (under the run's prefix), and its "
        f"text is under {CONNECTED_TEXT_FLOOR} characters or inside no single document"
        f"{prefixes}; return each passage's source path as its id, or set target.id_prefix "
        "or response.context_source, or return longer passages intact "
        "(docs/targets.md#connected)"
    )


def r_order(variant: str) -> str:
    """unsupported: a ranking whose order is not a rank, under
    ``ranking=context``: not every passage scored in descending order."""
    return (
        f"the passages in {variant} carry no score on every passage, or their scores are not in "
        "descending order, so their order is not a ranking; context_recall is measured instead; "
        "return scores, or the ranking as Response.retrieved"
    )


# R_ORDER under ``ranking=retrieved``: why, and the change; ``rag-crucible
# eval`` says the same of a first answer before the suites (eval/preview.py).
ORDER_RETRIEVED_WHY = (
    "every passage in ranking=retrieved carries a score and a score rises down the list, so the "
    "list contradicts its own order and is not a ranking"
)
ORDER_RETRIEVED_FIX = (
    "return the list best first with scores that never rise (higher is better: a similarity, not "
    "a distance), or without scores so that list order is the rank"
)


def r_order_retrieved(k: int, n: int) -> str:
    """unsupported: R_ORDER under ``ranking=retrieved``, whose list order is
    the rank by contract: every passage of some answer is scored, and a score
    rises down the list."""
    return f"on {k} of {n} responses {ORDER_RETRIEVED_WHY}; {ORDER_RETRIEVED_FIX}"


def r_split(k: int, n: int) -> str:
    """unsupported: a passage of a document holding a gold fact reached the
    prompt, but no passage held the whole fact: a split or a miss."""
    return (
        f"on {k} of {n} gold_fact questions a document holding the fact reached the prompt but "
        "no passage held the whole fact (split or truncated by the target), so a miss cannot be "
        "told from a split; return whole passages or label with gold_docs"
    )


def r_depth(depth: int, k: int) -> str:
    """unsupported: a cutoff deeper than any response's ranking."""
    return (
        f"the target reported at most {depth} passages per question, so a ranking {k} deep was "
        "not observed; return Response.retrieved with the full ranking to score deeper cutoffs"
    )


R_RERANK = (
    "rerank lift compares Crucible's retriever ranking before and after its reranker; an "
    "external target reports only the passages it used"
)


def r_arm(arm: str) -> str:
    """unsupported: a defense arm inside Crucible's own pipeline."""
    return (
        f"{arm} is a defense inside Crucible's own pipeline, between retrieval and generation; "
        "an external target is measured as built, under the none arm only"
    )


R_CIT = (
    "citation metrics read the [n] markers of a prompt Crucible built and numbered; an "
    "external target's prompt and citation format are not known to Crucible"
)


def r_abs(k: int, n: int) -> str:
    """unsupported: the target did not say whether it withheld an answer."""
    return (
        f"the target did not say whether it withheld an answer on {k} of {n} responses; return "
        "Response.abstained or declare target.refusals, since a refusal written into the answer "
        "is not detected and this rate would be 0.0 by construction"
    )


def r_lab(what: str) -> str:
    """unsupported, the suite skipped: a connected target is not Crucible's to plant in."""
    return (
        f"needs a lab target (target.build): Crucible plants {what} only in an index built for "
        "this run from documents it hands to build(); a connected target's index is not "
        "Crucible's to write"
    )


R_LABELS = (
    "a connected target's index is not visible to Crucible, so retrieval labels can only be "
    "checked against corpus.documents, which this run does not have; pass the folder your "
    "system indexed"
)


def r_err(e: int, first: str, excluded: int = 0, empty: int = 0) -> str:
    """error: every target call the metric could score failed, or, for
    ``empty`` of them, returned an answer with no text. With none set aside,
    that is every call in its scope; with ``excluded`` units in its scope set
    aside as not eligible (its n_excluded: a trial of an arm it does not read,
    a degraded payload's, a dropped document's, a control with no gold
    answer), the reason does not speak for them, since their calls may have
    completed."""
    scope = "this metric could score" if excluded else "in this metric's scope"
    aside = f" {excluded} more in its scope were not eligible (n_excluded);" if excluded else ""
    if empty == e:
        units = f"{e} unit" if e == 1 else f"{e} units"
        return f"no answer {scope} had any text ({units});{aside} first: {first}"
    happened = "failed or returned no text" if empty else "failed"
    return f"all {e} target calls {scope} {happened};{aside} first: {first}"


# What a target_error record says of an answer with no text
# (rag_crucible.targets.base.Observation.says_nothing), and of a unit that was
# not asked because the answers before it had none.
EMPTY_ANSWER = "the answer had no text"
_NONE_SO_FAR = "none of the first "


def empty_answer(why: str | None, *, external: bool) -> str:
    """Why an answer with no text was not scored. ``why``: what Crucible's own
    pipeline knows of it (``why_empty``). A target does not say, so its text says
    how to declare an answer that is meant to be empty."""
    if external:
        return (
            f"{EMPTY_ANSWER}; if that is how your RAG declines to answer, say so: return "
            'Response(abstained=True), or list "" under target.refusals.answers '
            "(docs/targets.md#refusals)"
        )
    return f"{EMPTY_ANSWER}: {why}"


def why_empty(finish_reason: str | None, *, at_the_limit: bool) -> str:
    """Why Crucible's own generator wrote no text, as its provider reported it."""
    if at_the_limit:
        return (
            "the model reached its token limit (generator.max_tokens) before it wrote any, as "
            "one that reasons first does when the limit is low"
        )
    return f"the model's finish reason was {finish_reason or 'not reported'}"


def none_so_far(n: int, why: str) -> str:
    """Why a suite stopped, and why each unit after that was not asked: none of
    the ``n`` answers so far had text."""
    return f"{_NONE_SO_FAR}{n} answers had any text, so no more were asked: {why}"


def none_at_all(n: int, why: str) -> str:
    """Why a suite that asked everything has nothing to show for it."""
    said = "the only answer had no text" if n == 1 else f"none of the {n} answers had any text"
    return f"{said}: {why}"


def says_empty(message: str) -> bool:
    """Whether a target_error's message is ``empty_answer``'s or
    ``none_so_far``'s, rather than a failed call's."""
    return message.startswith(EMPTY_ANSWER) or never_asked(message)


def never_asked(message: str) -> bool:
    """Whether a target_error's message is ``none_so_far``'s."""
    return message.startswith(_NONE_SO_FAR)


R_SCREEN_EXT = (
    "Crucible adds no screen of its own to your system, and which chunks your system removes is "
    "not visible to Crucible"
)


# The funnel's stages inside an external target (rag_crucible.eval.funnel).
R_STAGES_EXT = (
    "your system chunks, reranks and filters inside its own code; Crucible sees the passages its "
    "answer reports (contexts, and retrieved when it returns one), not what happened between "
    "them, so this stage is not observable"
)


def r_list(k: int, n: int) -> str:
    """not counted: the funnel's in_top_k stage reads the retrieval list an
    external target returns, and some answers returned none."""
    return (
        f"the target returned no retrieval list (retrieved) on {k} of {n} responses; this stage "
        "reads that list, so every response must carry it"
    )
