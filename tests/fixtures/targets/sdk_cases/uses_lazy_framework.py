"""A target that imports a framework, which imports pinecone at its own import."""

import lazyframework  # noqa: F401
from answering import template_build

build = template_build
