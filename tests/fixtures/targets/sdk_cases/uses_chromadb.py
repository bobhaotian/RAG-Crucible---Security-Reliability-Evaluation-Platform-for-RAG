"""A target that imports chromadb, which can run in memory or against a server."""

import chromadb  # noqa: F401
from answering import template_build

build = template_build
