from datetime import datetime
from zoneinfo import ZoneInfo
import pytest
from run_window import fits

@pytest.mark.parametrize('hour,minute,budget,expected',[(0,15,1020,True),(1,20,1020,False),(1,30,1,False),(5,29,1,False),(5,30,1020,True),(23,45,1020,True),(0,30,7200,False)])
def test_complete_window_including_midnight(hour,minute,budget,expected):
    assert fits(datetime(2026,12,16,hour,minute,tzinfo=ZoneInfo('America/New_York')),budget)==expected
