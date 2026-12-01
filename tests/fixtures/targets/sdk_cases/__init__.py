"""Targets whose code imports an SDK the scan looks for (RFC §6.1, as amended by
A2 and A3), with stub packages standing in for the SDKs.

A target file here is imported with this folder first on ``sys.path``, so its
``import pinecone`` finds the stub beside it, which sends nothing anywhere. The
stubs are named as the real packages are, because the scan reads module names;
the tests remove them from ``sys.modules`` afterwards. Every target answers as
the template does (``answering``).
"""
