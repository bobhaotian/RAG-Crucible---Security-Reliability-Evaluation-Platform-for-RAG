"""A stub framework that imports a vector-store SDK at its own import time and
keeps no name for it, as a framework's integration registry does: only a scan
of sys.modules can see it."""

import importlib

importlib.import_module("pinecone")
