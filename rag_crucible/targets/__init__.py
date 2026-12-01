"""The system under test, and the public types a target's code may use.

Bring-your-own-RAG targets: ``build(documents)`` receives ``LabDocuments`` (a tuple
of ``Document``) and may return any answerer; an answer may be a ``Response`` or a
plain ``str``, ``dict`` or framework object. Those types are exported here.

``base`` holds the internal seam the evaluation suites see: what a suite asks of a
system (``SystemUnderTest``) and what it reads back (``Observation``, ``Ranking``,
``Passage``). ``managed`` wraps Crucible's own ``RagPipeline`` in it. Importing this
package loads no index, model or framework.
"""

from rag_crucible.targets.types import Context, Document, LabDocuments, Response

__all__ = ["Context", "Document", "LabDocuments", "Response"]
