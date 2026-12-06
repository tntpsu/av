"""Candidate metrics cannot reward background dominance or split leakage."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from perception.models.segmentation_model import SimpleSegNet
from training.utils.geometry_labels import SCHEMA,sha256
from training.scripts.train_geometry_candidate import (GeometryDataset,counts_metrics,evaluate,group_regressions,pixel_counts,train_candidates,validate_manifest)


def sample_manifest(tmp_path):
    samples=[]
    for i,split in enumerate(['train','val','val','test','test']):
        count=100 if split=='train' else 10
        identity=hashlib.sha256(f'drive-{i}'.encode()).hexdigest()
        for frame in range(count):
            image=np.zeros((64,64,3),np.uint8);image[:,:,2]=120;image[24:50,8:12]=255;image[24:50,50:54]=255
            mask=np.zeros((64,64),np.uint8);mask[24:50,8:12]=2;mask[24:50,50:54]=2;mask[:5]=255
            ids=np.zeros((64,64),np.uint8);ids[24:50,8:12]=1;ids[24:50,50:54]=3;ids[:5]=255
            paths={}
            for kind,pixels in [('image',image),('mask',mask),('boundaries',ids)]:
                path=tmp_path/f'{i}_{frame}_{kind}.png';cv2.imwrite(str(path),pixels);paths[kind]=path.name
            samples.append({'source_sha256':identity,'split':split,'frame':frame,'track_id':f'road{i}','lane_count':2,**paths,
                            'sha256':{k:sha256(tmp_path/v) for k,v in paths.items()}})
    p=tmp_path/'manifest.json';p.write_text(json.dumps({'schema':SCHEMA,'artifact_hash_schema':'sha256_per_sample_v1','samples':samples}))
    return p


def test_all_background_prediction_fails_foreground_and_left_edge():
    truth=torch.zeros((64,64),dtype=torch.int64);truth[20:40,8:12]=2
    ids=torch.zeros_like(truth);ids[truth==2]=1
    result=counts_metrics(pixel_counts(torch.zeros_like(truth),truth,ids))
    assert result['foreground_iou']==0 and result['left_edge_recall']==0
    assert result['fn']==80


def test_ignore_pixels_do_not_count_as_foreground_or_false_positive():
    truth=torch.zeros((16,16),dtype=torch.int64);truth[:8]=255;truth[10:12,2:4]=2
    ids=torch.zeros_like(truth);ids[truth==2]=1
    pred=torch.zeros_like(truth);pred[:8]=2;pred[truth==2]=2
    result=counts_metrics(pixel_counts(pred,truth,ids))
    assert result['foreground_iou']==1 and result['left_edge_recall']==1


def test_reader_checks_png_hashes_and_source_splits(tmp_path):
    p=sample_manifest(tmp_path);data,splits=validate_manifest(p)
    assert len(splits['train'])==100
    sample=data['samples'][0]
    (tmp_path/sample['mask']).write_bytes(b'changed')
    with pytest.raises(ValueError,match='artifact changed'):validate_manifest(p)


def test_manifest_cannot_move_one_drive_into_a_holdout(tmp_path):
    p=sample_manifest(tmp_path);data=json.loads(p.read_text())
    data['samples'][1]['split']='val';p.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='crosses'):validate_manifest(p)


def test_group_regression_is_not_hidden_by_an_overall_win():
    baseline={'by_source':{'a':{'foreground_iou':.99},'b':{'foreground_iou':.3}}}
    candidate={'by_source':{'a':{'foreground_iou':.90},'b':{'foreground_iou':.95}}}
    result=group_regressions(baseline,candidate)
    assert len(result)==1 and result[0]['source_sha256']=='a'
    assert result[0]['metric']=='foreground_iou'


def test_left_edge_regression_is_not_hidden_by_better_foreground():
    baseline={'by_source':{'a':{'foreground_iou':.85,'left_edge_recall':.95,'left_edge_pixels':100}}}
    candidate={'by_source':{'a':{'foreground_iou':.95,'left_edge_recall':.50,'left_edge_pixels':100}}}
    result=group_regressions(baseline,candidate)
    assert len(result)==1 and result[0]['metric']=='left_edge_recall'


def test_one_epoch_produces_only_an_isolated_candidate(tmp_path):
    manifest=sample_manifest(tmp_path)
    init=tmp_path/'active.pt';torch.manual_seed(1);torch.save(SimpleSegNet().state_dict(),init)
    before=sha256(init);out=tmp_path/'candidate'
    result=train_candidates(manifest,init,out,learning_rates=(1e-3,),epochs=1,batch_size=10,max_minutes=1,
                            target=1.,device_name='cpu',size=(64,64))
    assert sha256(init)==before and result['active_checkpoint_changed'] is False
    assert (out/'result.json').is_file() and len(result['runs'])==1
    assert Path(result['best']['checkpoint']).is_file()
    assert result['selected_checkpoint_sha256']==sha256(Path(result['best']['checkpoint']))
    assert result['test']['status']=='measured'
    with pytest.raises(ValueError,match='already exists'):
        train_candidates(manifest,init,out)



@pytest.mark.parametrize('architecture',['existing','rgb_refine_v1'])
def test_precision_training_defers_test_and_keeps_both_checkpoints(tmp_path,monkeypatch,architecture):
    import training.scripts.train_geometry_candidate as trainer
    manifest=sample_manifest(tmp_path)
    active=tmp_path/'active.pt';initial=tmp_path/'initial.pt'
    torch.manual_seed(11);torch.save(SimpleSegNet().state_dict(),active)
    torch.manual_seed(12);torch.save(SimpleSegNet().state_dict(),initial)
    hashes=[sha256(active),sha256(initial)]
    original=trainer.evaluate
    def validation_only(model,loader,device):
        assert all(s['split']=='val' for s in loader.dataset.samples), 'Final test was consumed before validation passed'
        return original(model,loader,device)
    monkeypatch.setattr(trainer,'evaluate',validation_only)
    result=train_candidates(manifest,initial,tmp_path/'precision',baseline_checkpoint=active,
                            learning_rates=(1e-4,),loss_modes=('uniform_ce_iou',),epochs=1,batch_size=10,
                            max_minutes=1,target=1.,device_name='cpu',size=(64,64),require_validation_before_test=True,model_architecture=architecture,balance_lane_count=True)
    assert result['test_evaluation']=='deferred_validation_not_eligible'
    assert 'test' not in result and result['offline_candidate_ready'] is False
    assert [sha256(active),sha256(initial)]==hashes
    assert result['initial_checkpoint_changed'] is False
    assert sum(result['best']['best']['sampled_lane_counts'].values())==100
    config=json.loads((tmp_path/'precision/config.json').read_text())
    assert config['baseline_checkpoint_sha256']==hashes[0] and config['init_checkpoint_sha256']==hashes[1]
    assert result['best']['loss_mode']=='uniform_ce_iou'
    assert result['best']['model_architecture']==architecture
    if architecture=='rgb_refine_v1':assert result['best']['trainable_parameters']==467



def test_lane_count_balancing_restores_minority_exposure():
    from training.scripts.train_geometry_candidate import lane_count_sampler
    samples=[{'lane_count':2}]*90+[{'lane_count':3}]*10
    first=list(lane_count_sampler(samples,torch.Generator().manual_seed(7)))
    second=list(lane_count_sampler(samples,torch.Generator().manual_seed(7)))
    assert first==second and len(first)==100
    minority=sum(samples[i]['lane_count']==3 for i in first)
    assert 30<=minority<=70
    with pytest.raises(ValueError,match='proven lane counts'):
        lane_count_sampler([{}],torch.Generator())
