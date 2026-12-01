"""A target that imports LangChain's PGVector store: a server, so the store gate."""

from answering import template_build
from langchain_community.vectorstores import PGVector  # noqa: F401

build = template_build
