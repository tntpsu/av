import numpy as np
import pytest
import importlib.util
from pathlib import Path
# tools/analyze.py is an existing CLI and shadows the non-package directory.
_spec=importlib.util.spec_from_file_location('junction_preview_cli',Path(__file__).resolve().parents[1]/'tools/analyze/evaluate_junction_preview.py')
_module=importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
validate_pair,metrics=_module.validate_pair,_module.metrics


def test_rgb_teacher_pair_agrees_before_network_evaluation():
    rgb=np.zeros((64,80,3),np.uint8); teacher=np.zeros((64,80),np.uint8)
    rgb[30:50,39:42]=255; teacher[30:50,39:42]=255
    truth,agreement=validate_pair(rgb,teacher,(64,80))
    assert agreement==1 and truth.sum()==60


@pytest.mark.parametrize('defect',['empty_rgb','shifted_rgb','empty_teacher','shape'])
def test_invalid_render_never_becomes_a_model_failure(defect):
    rgb=np.zeros((64,80,3),np.uint8); teacher=np.zeros((64,80),np.uint8)
    teacher[30:50,39:42]=255; rgb[30:50,39:42]=255
    if defect=='empty_rgb':rgb[:]=0
    if defect=='shifted_rgb':rgb=np.roll(rgb,4,axis=1)
    if defect=='empty_teacher':teacher[:]=0
    if defect=='shape':rgb=rgb[:40]
    with pytest.raises(ValueError):validate_pair(rgb,teacher,(64,80))


def test_no_truth_is_explicitly_unmeasurable():
    result=metrics(np.zeros((4,4),bool),np.zeros((4,4),bool),np.s_[:,:])
    assert result['iou_pct'] is None and result['recall_pct'] is None
