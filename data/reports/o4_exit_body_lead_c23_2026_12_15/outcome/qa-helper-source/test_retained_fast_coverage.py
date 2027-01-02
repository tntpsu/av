import pytest
from audit_retained_fast_coverage import sustained_fast

@pytest.mark.parametrize('times,expected',[([],False),([1.],False),([1.,1.49],False),
    ([1.,1.5],True),([1.,2.],True)])
def test_original_half_second_two_source_requirement(times,expected):
    assert sustained_fast(times)==expected
