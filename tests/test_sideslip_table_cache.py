from dataclasses import replace
import numpy as np
from control.sideslip_plant import SideslipLead,NEUTRAL_BICYCLE_2026_11_13,model_lead


def test_response_table_matches_direct_identification_for_each_parameter_set():
    for constants in (NEUTRAL_BICYCLE_2026_11_13,replace(NEUTRAL_BICYCLE_2026_11_13,Iz=4100.)):
        speeds=(5.,10.,12.,15.)
        table=SideslipLead(constants,speeds)
        expected=np.array([max(0.,model_lead(constants,v)['lead_s']) for v in speeds])
        expected=np.where(np.isfinite(expected),expected,0.)
        assert np.array_equal(table._t,expected)
        assert np.array_equal(SideslipLead(constants,speeds)._t,expected)


def test_cached_scalars_do_not_share_mutable_response_arrays_or_speed_keys():
    a=SideslipLead();b=SideslipLead();before=b.table()
    a._v[0]=-100.;a._t[:]=99.
    assert b.table()==before and SideslipLead().table()==before
    c=SideslipLead(speeds=(4.,8.,12.))
    assert set(c.table())=={4.,8.,12.}
