"""Ground-truth projection, visible-paint semantics and split safety contracts."""
import json
from pathlib import Path
import shutil

import h5py
import numpy as np
import pytest
import yaml

from training.utils.geometry_labels import (Camera,IGNORE,LabelUnavailable,RoadMarkings,boundary_instances,make_frame_label,record_split,visible_paint_labels)
from training.scripts.prepare_geometry_dataset import prepare,resolve_sources


def road(tmp_path,lanes=2,traffic=False):
    p=tmp_path/'road.yml'
    cfg={'lanes':lanes,'road_width':lanes*3.6,'lane_width_m':3.6,'lane_line_width':.2,'sample_spacing':1.,'segments':[{'type':'straight','length':80}]}
    if traffic:cfg['lead_vehicle']={'enabled':True}
    p.write_text(yaml.safe_dump(cfg))
    return p


def test_white_left_edge_is_foreground_and_dash_gaps_stay_background():
    image=np.full((100,100,3),100,np.uint8)
    image[55:65,20:23]=255  # left road edge, deliberately white
    image[55:65,75:78]=255
    image[70:74,75:78]=255  # gap at rows 65:70 is road
    image[60:63,48:51]=(255,220,0)
    image[50:55,4:7]=255  # unknown white object outside the geometry
    image[85:,20:23]=255  # hood must stay background
    c={1:np.zeros((100,100),np.uint8),2:np.zeros((100,100),np.uint8)}
    c[2][:,20:23]=c[2][:,75:78]=1;c[1][:,48:51]=1
    labels=visible_paint_labels(image,c)
    assert np.all(labels[55:65,20:23]==2)
    assert np.all(labels[60:63,48:51]==1)
    assert np.all(labels[65:70,75:78]==0)
    assert np.all(labels[50:55,4:7]==IGNORE)
    assert np.all(labels[85:,20:23]==0)


def test_all_white_dividers_are_valid_without_a_yellow_class(tmp_path):
    r=RoadMarkings(road(tmp_path,lanes=3))
    assert [c for _,c,_,_ in r.boundaries]==[2,2,2,2]
    centers=[edges[20].mean(axis=0) for _,_,_,edges in r.boundaries]
    assert [p[0] for p in centers]==pytest.approx([-5.4,-1.8,1.8,5.4])
    assert all(p[1]==pytest.approx(.05) for p in centers)
    assert np.linalg.norm(r.boundaries[0][3][20,1]-r.boundaries[0][3][20,0])==pytest.approx(.2)


def test_open_road_sampling_never_wraps_back_to_the_start(tmp_path):
    r=RoadMarkings(road(tmp_path))
    p,_=r.sample(np.array([79.,81.]))
    assert p[1,2]>79.9 and p[0,2]==pytest.approx(79.)


def calibration(f,offset=0):
    f['vehicle/position']=[[0.,0.,0.]];f['vehicle/rotation']=[[0.,0.,0.,1.]]
    for prefix,v in [('camera_pos',[0.,2.,0.]),('camera_forward',[0.,0.,1.])]:
        for axis,x in zip('xyz',v):f[f'vehicle/{prefix}_{axis}']=[x]
    f['vehicle/camera_horizontal_fov']=[90.];f['vehicle/camera_field_of_view']=[90.]
    world=np.array([[3.6,0,z] for z in [5,10,15,20]],np.float32)
    truth=np.array([[320+3.6/z*320,240+2/z*240+offset] for z in [5,10,15,20]],np.float32)
    for key,data in [('world_xyz',world),('screen_xy',truth)]:
        d=f.create_dataset('vehicle/right_lane_fiducials_'+key,(1,),dtype=h5py.vlen_dtype(np.float32));d[0]=data.ravel()


def test_projection_must_match_independent_unity_screen_truth(tmp_path):
    with h5py.File(tmp_path/'good.h5','w') as f:
        calibration(f)
        c=Camera.from_recording(f,0,(480,640,3))
        assert c.calibration_check(f,0)['max_error_px']<.001
    with h5py.File(tmp_path/'bad.h5','w') as f:
        calibration(f,offset=10)
        c=Camera.from_recording(f,0,(480,640,3))
        with pytest.raises(LabelUnavailable,match='reprojection error'):
            c.calibration_check(f,0)


@pytest.mark.parametrize('axis', ['pitch','roll'])
def test_local_mount_height_becomes_world_pose_on_a_grade_or_roll(tmp_path,axis):
    angle=np.deg2rad(10);s,c=np.sin(angle),np.cos(angle)
    car=np.array([10.,100.,20.]);local=np.array([0.,1.2,.3])
    if axis=='pitch':
        rotation=np.array([[1,0,0],[0,c,-s],[0,s,c]],float)
        quat=[np.sin(angle/2),0,0,np.cos(angle/2)]
    else:
        rotation=np.array([[c,-s,0],[s,c,0],[0,0,1]],float)
        quat=[0,0,np.sin(angle/2),np.cos(angle/2)]
    actual=car+rotation@local
    forward=rotation@np.array([0.,0.,1.]);up=rotation@np.array([0.,1.,0.])
    world=np.array([[13.6,100.,20+z] for z in [5.,10.,15.,20.]])
    rel=(world-actual)@rotation
    truth=np.column_stack((320+rel[:,0]/rel[:,2]*320,240-rel[:,1]/rel[:,2]*240))
    with h5py.File(tmp_path/f'{axis}.h5','w') as f:
        calibration(f)
        f['vehicle/position'][0]=car;f['vehicle/rotation'][0]=quat
        for name,v in [('camera_pos',[actual[0],local[1],actual[2]]),('camera_forward',forward)]:
            for dim,x in zip('xyz',v):f[f'vehicle/{name}_{dim}'][0]=x
        f['vehicle/right_lane_fiducials_world_xyz'][0]=world.astype(np.float32).ravel()
        f['vehicle/right_lane_fiducials_screen_xy'][0]=truth.astype(np.float32).ravel()
        camera=Camera.from_recording(f,0,(480,640,3))
        assert camera.position==pytest.approx(actual)
        assert camera.up==pytest.approx(up)
        assert camera.calibration_check(f,0)['max_error_px']<.001


def test_placeholders_are_rejected_before_image_or_geometry_read(tmp_path):
    with h5py.File(tmp_path/'placeholder.h5','w') as f:
        f['camera/image_is_placeholder']=[1]
        with pytest.raises(LabelUnavailable,match='placeholder'):
            make_frame_label(f,0,RoadMarkings(road(tmp_path)))


def test_nearby_traffic_is_excluded_instead_of_painting_through_cars(tmp_path):
    r=RoadMarkings(road(tmp_path,traffic=True))
    with h5py.File(tmp_path/'traffic.h5','w') as f:
        f['vehicle/lane_traffic_leader_gap_m']=[[-1.,100.,-1.,-1.]]
        f['vehicle/lane_traffic_follower_gap_m']=[[-1.,-1.,-1.,-1.]]
        r.reject_occluded_frame(f,0)
        f['vehicle/lane_traffic_leader_gap_m'][0]=[20.,-1.,-1.,-1.]
        with pytest.raises(LabelUnavailable,match='occlusion'):
            r.reject_occluded_frame(f,0)


def test_recording_splits_are_deterministic_and_reject_invalid_fractions():
    assert len({record_split('a') for _ in range(50)})==1
    with pytest.raises(ValueError):record_split('a',.8,.3)


def test_boundary_instance_ties_are_unmeasured():
    labels=np.array([[2,2,2,IGNORE]],np.uint8)
    maps=[(0,np.array([[1,1,0,0]],np.uint8)),(1,np.array([[0,1,1,0]],np.uint8))]
    assert boundary_instances(labels,maps).tolist()==[[1,IGNORE,2,IGNORE]]


def test_renamed_copies_cannot_leak_across_splits(tmp_path):
    track=road(tmp_path)
    a=tmp_path/'a.h5'
    with h5py.File(a,'w') as f:f.attrs['metadata']=json.dumps({'recording_provenance':{'track_id':'road'}})
    b=tmp_path/'renamed.h5';shutil.copyfile(a,b)
    manifest=tmp_path/'input.json'
    manifest.write_text(json.dumps({'recordings':[{'recording':str(a),'track_yaml':str(track),'split':'train'},{'recording':str(b),'track_yaml':str(track),'split':'val'}]}))
    with pytest.raises(ValueError,match='across splits'):
        prepare(manifest,tmp_path/'new-dataset')
    assert not (tmp_path/'new-dataset').exists()


def test_pinned_source_hash_is_checked_before_preparation(tmp_path):
    path=tmp_path/'drive.h5';path.write_bytes(b'changed after preregistration')
    manifest=tmp_path/'input.json'
    manifest.write_text(json.dumps({'recordings':[{'recording':str(path),'source_sha256':'0'*64,'split':'train'}]}))
    with pytest.raises(ValueError,match='Pinned source content changed'):
        prepare(manifest,tmp_path/'new-dataset')
    assert not (tmp_path/'new-dataset').exists()
