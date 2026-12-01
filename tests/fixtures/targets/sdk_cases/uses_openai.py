"""A target that imports a model API's SDK (never called here)."""

from answering import template_build
from openai import OpenAI  # noqa: F401

build = template_build
