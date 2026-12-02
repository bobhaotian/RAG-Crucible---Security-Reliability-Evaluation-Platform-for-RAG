"""A target whose own module imports urllib.request, the standard library's HTTP
client, as a dotted import: the module binds the name ``urllib``."""

import urllib.request  # noqa: F401

from answering import template_build

build = template_build
