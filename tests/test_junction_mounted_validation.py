import importlib.util
from pathlib import Path
import numpy as np
import pytest
_spec=importlib.util.spec_from_file_location('mounted_validation',Path(__file__).resolve().parents[1]/'tools/analyze/evaluate_junction_mounted.py')
_m=importlib.util.module_from_spec(_spec);_spec.loader.exec_module(_m)


def test_contrast_validates_paint_independently_of_bright_car_pixels():
    rgb=np.zeros((64,80,3),np.uint8);black=rgb.copy();teacher=np.zeros((64,80),np.uint8)
    rgb[20:40,30:34]=210;teacher[20:40,30:34]=255
    rgb[50:,10:70]=255;black[50:,10:70]=255  # car bright pixels unchanged
    truth,agreement=_m.contrast_check(rgb,black,teacher)
    assert agreement==1 and truth.sum()==80
    shifted=np.roll(teacher,5,axis=1)
    assert _m.contrast_check(rgb,black,shifted)[1]<.99


def test_empty_rgb_cannot_pass_paint_teacher():
    rgb=np.zeros((64,80,3),np.uint8);teacher=np.zeros((64,80),np.uint8);teacher[20:40,30:34]=255
    assert _m.contrast_check(rgb,rgb,teacher)[1]==0
    with pytest.raises(ValueError):_m.contrast_check(rgb,rgb,teacher[:20])


def test_native_camera_fiducials_use_top_left_image_coordinates():
    vector=lambda x,y,z:dict(x=x,y=y,z=z)
    points=[(0,0,10),(1,0,10),(-1,0,10)]
    capture=dict(camera_position=vector(0,2,0),camera_forward=vector(0,0,1),camera_up=vector(0,1,0),vertical_fov_deg=90,horizontal_fov_deg=float(np.degrees(2*np.arctan(4/3))),
        fiducials=[dict(world=vector(*p),screen_top_left=dict(x=320+p[0]*24,y=288)) for p in points])
    assert _m.reproject(capture,640,480)['max_error_px']<1e-10
    capture['fiducials'][0]['screen_top_left']['x']+=5
    assert _m.reproject(capture,640,480)['max_error_px']>2


def test_legacy_control_roi_is_a_ground_depth_limit():
    c=dict(camera_position=dict(x=0,y=2,z=0),camera_forward=dict(x=0,y=0,z=1),camera_up=dict(x=0,y=1,z=0),vertical_fov_deg=90,horizontal_fov_deg=float(np.degrees(2*np.arctan(4/3))))
    mask=_m.near_field_mask(c,640,480,0,10)
    assert not mask[100,320] and not mask[260,320] and mask[300,320]
