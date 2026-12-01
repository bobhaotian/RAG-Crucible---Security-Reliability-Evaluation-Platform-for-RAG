"""A target whose local module (my_store) imports pinecone."""

import my_store  # noqa: F401
from answering import template_build

build = template_build
