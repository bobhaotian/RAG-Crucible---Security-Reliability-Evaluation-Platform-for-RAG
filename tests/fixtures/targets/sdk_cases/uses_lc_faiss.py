"""A target that imports LangChain's FAISS store: in process, no store gate."""

from answering import template_build
from langchain_community.vectorstores import FAISS  # noqa: F401

build = template_build
