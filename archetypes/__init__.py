from importlib.metadata import version

from archetypes.numpy import (
    AA,
    ADA,
    NAA,
    BiAA,
    FairAA,
    KernelAA,
)

__all__ = [
    "AA",
    "BiAA",
    "NAA",
    "ADA",
    "FairAA",
    "KernelAA",
]

__version__ = version("archetypes")
