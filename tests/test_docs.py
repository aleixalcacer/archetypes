import doctest

import pytest

from archetypes import AA, ADA, NAA, FairAA, KernelAA
from archetypes.metrics import normalized_mutual_info


@pytest.mark.parametrize("obj", [AA, ADA, FairAA, KernelAA, NAA, normalized_mutual_info])
def test_examples(obj):
    (test,) = doctest.DocTestFinder(recurse=False).find(obj, obj.__name__)
    assert test.examples
    assert doctest.DocTestRunner().run(test).failed == 0
