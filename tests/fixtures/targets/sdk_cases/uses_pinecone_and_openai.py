"""A target that imports a vector store and a model API (neither called here)."""

import pinecone  # noqa: F401
from answering import template_build
from openai import OpenAI  # noqa: F401

build = template_build
