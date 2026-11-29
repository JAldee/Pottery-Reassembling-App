"""potsherd: reassemble broken pottery from images of its fragments.

The package is split in two layers:

* ``potsherd.core`` holds ideas that do not care about the number of
  dimensions: rigid poses stored as homogeneous matrices, pair matches,
  and assemblies. The future 3D version reuses these unchanged.
* ``potsherd.twod`` holds the 2D-specific pieces: making synthetic broken
  pots, loading fragment photos, matching edges, and drawing results.
"""

__version__ = "0.1.0"
