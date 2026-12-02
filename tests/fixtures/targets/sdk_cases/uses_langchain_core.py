"""A LangChain target over an in-process store: langchain_core imports langsmith,
which this code never names."""

from answering import template_build
from langchain_core.vectorstores import InMemoryVectorStore  # noqa: F401

build = template_build
