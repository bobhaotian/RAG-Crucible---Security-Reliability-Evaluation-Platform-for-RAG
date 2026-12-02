"""A target whose build() imports pinecone: only the scan after the probe's
builds can see it."""

from answering import template_build


def build(documents):
    import pinecone  # noqa: F401

    return template_build(documents)
