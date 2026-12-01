"""A target whose build() imports openai: only the scan after the probe's builds
can see it."""

from answering import template_build


def build(documents):
    import openai  # noqa: F401

    return template_build(documents)
