"""A target whose own code imports langsmith's tracing decorator."""

from answering import template_build
from langsmith import traceable

build = traceable(template_build)
