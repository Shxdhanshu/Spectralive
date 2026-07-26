"""SPECTRALIVE -- unified physical & digital face attack detection.

Single-frame passive liveness. Two branches (spatial texture + wavelet spectral),
late fusion, binary head + auxiliary attack-family head.

Scope boundary: this package solves the PIXEL layer only -- given one image, is it a
live capture or an attack? It does not attempt the session layer (device attestation,
virtual-camera driver enumeration, cryptographic frame signing). Those are systems
defences requiring SDK/OS access, not machine learning.
"""

__version__ = "0.1.0"
