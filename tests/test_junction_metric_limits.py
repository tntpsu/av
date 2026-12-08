from itertools import product
import cv2
import numpy as np
import pytest
from tools.junction_metric_limits import nearest_mask_iou_ceiling


@pytest.mark.parametrize('seed',range(8))
def test_exact_ceiling_matches_independent_exhaustive_labeling(seed):
    truth=np.random.default_rng(seed).random((5,7))<.3
    best=0.
    # Six model pixels, four eligible after the same hood rule. Exhaust every
    # possible binary classifier output, independent of the prefix optimizer.
    for bits in product((0,1),repeat=4):
        grid=np.zeros((3,2),np.uint8);grid[:2]=np.array(bits).reshape(2,2)
        predicted=cv2.resize(grid,(7,5),interpolation=cv2.INTER_NEAREST)>0
        union=(truth|predicted).sum()
        if union:best=max(best,100*float((truth&predicted).sum())/union)
    actual=nearest_mask_iou_ceiling(truth,(3,2),hood_start_ratio=.8)
    assert actual['max_iou_pct']==pytest.approx(best,abs=1e-12)


def test_empty_truth_is_unmeasurable_and_all_masked_truth_has_zero_ceiling():
    assert nearest_mask_iou_ceiling(np.zeros((5,7),bool),(3,2))['max_iou_pct'] is None
    truth=np.zeros((5,7),bool);truth[-1]=True
    assert nearest_mask_iou_ceiling(truth,(3,2),hood_start_ratio=0)['max_iou_pct']==0


def test_unresized_unmasked_mask_can_represent_every_paint_pixel():
    truth=np.eye(5,dtype=bool)
    assert nearest_mask_iou_ceiling(truth,(5,5),hood_start_ratio=1)['max_iou_pct']==100
