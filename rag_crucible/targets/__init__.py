"""The system under test, as the evaluation suites see it.

``base`` holds the internal seam: what a suite asks of a system (``SystemUnderTest``)
and what it reads back (``Observation``, ``Ranking``, ``Passage``). ``managed``
wraps Crucible's own ``RagPipeline`` in it. Importing this package loads no
index, model or framework.
"""
