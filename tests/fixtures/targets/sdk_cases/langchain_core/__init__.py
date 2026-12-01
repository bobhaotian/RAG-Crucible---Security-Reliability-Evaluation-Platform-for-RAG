"""A stub of langchain_core, which imports langsmith at its own import time, as
the real one does, whether or not tracing is on. The real package lies in
site-packages, which the scan never reads as the target's own code; this stub
lies beside the targets, so it keeps no name for langsmith, as such code holds
none of the target's."""

import importlib

importlib.import_module("langsmith")
