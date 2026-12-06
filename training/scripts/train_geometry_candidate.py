#!/usr/bin/env python3
"""Bounded fine-tuning of isolated candidates; never changes the active model.

Consumes only geometry_visible_paint_v1 manifests. Whole-drive splits and saved
PNG hashes are verified. Select on validation drives, evaluate test drives once.
"""
from __future__ import annotations
import argparse
from collections import defaultdict,Counter
import json
from pathlib import Path
import random
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
sys.path[:0]=[str(ROOT),str(ROOT/'tools')]
import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader,Dataset,WeightedRandomSampler
from perception.models.segmentation_model import load_segmentation_model,refinement_candidate,segmentation_checkpoint_payload
from training.utils.geometry_labels import SCHEMA,IGNORE,sha256
from training.utils.segmentation_loss import LOSS_MODES,SegmentationLoss


def local_path(root,name):
    p=(root/name).resolve()
    if not p.is_relative_to(root.resolve()) or not p.is_file():raise ValueError('Dataset path escapes its root or is missing')
    return p


def validate_manifest(path):
    path=Path(path).resolve();data=json.loads(path.read_text())
    if data.get('schema')!=SCHEMA:raise ValueError('Use a geometry_visible_paint_v1 dataset, not historical colour pseudo-labels')
    if data.get('artifact_hash_schema')!='sha256_per_sample_v1':raise ValueError('Rebuild the dataset with per-PNG hashes before training')
    samples=data.get('samples',[])
    if not samples:raise ValueError('Dataset has no labelled samples')
    groups={};seen=set();splits=defaultdict(list)
    for sample in samples:
        identity=sample['source_sha256'];split=sample['split']
        if split not in ['train','val','test']:raise ValueError('Unknown dataset split')
        if identity in groups and groups[identity]!=split:raise ValueError('A source drive crosses dataset splits')
        groups[identity]=split
        key=(identity,int(sample['frame']))
        if key in seen:raise ValueError('Duplicate source frame in dataset')
        seen.add(key)
        for name in ['image','mask','boundaries']:
            artifact=local_path(path.parent,sample[name])
            if sha256(artifact)!=sample.get('sha256',{}).get(name):raise ValueError(f'Dataset artifact changed: {name}')
        if not isinstance(sample.get('track_id'),str) or not sample['track_id']:raise ValueError('Sample track identity missing')
        splits[split].append(sample)
    if any(not splits[s] for s in ['train','val','test']):raise ValueError('Train, validation and test each need separate whole drives')
    return data,dict(splits)


def lane_count_sampler(samples,generator):
    groups=[sample.get('lane_count') for sample in samples]
    if not groups or any(type(n) is not int or not 1<=n<=4 for n in groups):
        raise ValueError('Balanced training needs proven lane counts for every sample')
    counts=Counter(groups)
    return WeightedRandomSampler([1./counts[n] for n in groups],len(samples),replacement=True,generator=generator)


class GeometryDataset(Dataset):
    def __init__(self,root,samples,size=(512,256),horizontal_flip_probability=0.,seed=20261205):
        self.root=Path(root);self.samples=samples;self.size=size
        if not np.isfinite(horizontal_flip_probability) or not 0<=horizontal_flip_probability<=1:
            raise ValueError('Horizontal flip probability must be between zero and one')
        if horizontal_flip_probability and any(type(s.get('lane_count')) is not int or not 1<=s['lane_count']<=4 for s in samples):
            raise ValueError('Paired flips need proven lane counts for every sample')
        self.horizontal_flip_probability=horizontal_flip_probability
        self.reset_augmentation(seed)
    def reset_augmentation(self,seed):self.augmentation_rng=np.random.default_rng(seed)
    def __len__(self):return len(self.samples)
    def __getitem__(self,i):
        sample=self.samples[i]
        image=cv2.imread(str(local_path(self.root,sample['image'])),cv2.IMREAD_COLOR)
        mask=cv2.imread(str(local_path(self.root,sample['mask'])),cv2.IMREAD_GRAYSCALE)
        ids=cv2.imread(str(local_path(self.root,sample['boundaries'])),cv2.IMREAD_GRAYSCALE)
        if image is None or mask is None or ids is None:raise ValueError('Unreadable dataset PNG')
        if image.shape[:2]!=mask.shape or mask.shape!=ids.shape:raise ValueError('Image, semantic mask and boundary IDs do not align')
        if not set(np.unique(mask)).issubset({0,1,2,IGNORE}):raise ValueError('Invalid semantic mask class')
        image=cv2.cvtColor(image,cv2.COLOR_BGR2RGB)
        image=cv2.resize(image,self.size,interpolation=cv2.INTER_LINEAR)
        mask=cv2.resize(mask,self.size,interpolation=cv2.INTER_NEAREST)
        ids=cv2.resize(ids,self.size,interpolation=cv2.INTER_NEAREST)
        if self.horizontal_flip_probability and self.augmentation_rng.random()<self.horizontal_flip_probability:
            image=np.flip(image,axis=1).copy();mask=np.flip(mask,axis=1).copy();ids=np.flip(ids,axis=1).copy()
            lane_count=sample['lane_count']
            if not set(np.unique(ids)).issubset({0,IGNORE,*range(1,lane_count+2)}):
                raise ValueError('Boundary IDs exceed the proven lane count')
            boundary=(ids>0)&(ids!=IGNORE)
            ids[boundary]=lane_count+2-ids[boundary]
        return (torch.from_numpy(np.transpose(image.astype(np.float32)/255,(2,0,1))),torch.from_numpy(mask.astype(np.int64)),
                torch.from_numpy(ids.astype(np.int64)),sample['source_sha256'],sample['track_id'])


def counts_metrics(count):
    tp,fp,fn,left_tp,left_n,hood_fp,hood_n=map(int,count)
    union=tp+fp+fn
    return {'status':'measured' if union and left_n else 'unmeasured','foreground_iou':tp/union if union else None,
            'left_edge_recall':left_tp/left_n if left_n else None,'left_edge_pixels':left_n,
            'foreground_precision':tp/(tp+fp) if tp+fp else None,'foreground_recall':tp/(tp+fn) if tp+fn else None,
            'hood_false_foreground_rate':hood_fp/hood_n if hood_n else None,'tp':tp,'fp':fp,'fn':fn}


def pixel_counts(prediction,truth,ids):
    valid=truth!=IGNORE;positive=(truth>0)&valid;pred=prediction>0;left=(ids==1)&positive
    hood=torch.zeros_like(valid);hood[int(valid.shape[0]*.8):]=True;hood &=valid
    return np.array([int((pred&positive).sum()),int((pred&valid&~positive).sum()),int((~pred&positive).sum()),
                     int((pred&left).sum()),int(left.sum()),int((pred&hood).sum()),int(hood.sum())],dtype=np.int64)


def evaluate(model,loader,device):
    total=np.zeros(7,np.int64);by_source=defaultdict(lambda:np.zeros(7,np.int64));by_track=defaultdict(lambda:np.zeros(7,np.int64))
    model.eval()
    with torch.no_grad():
        for images,masks,ids,sources,tracks in loader:
            predictions=model(images.to(device)).argmax(dim=1).cpu()
            for pred,truth,boundary,source,track in zip(predictions,masks,ids,sources,tracks):
                count=pixel_counts(pred,truth,boundary);total+=count;by_source[source]+=count;by_track[track]+=count
    result=counts_metrics(total)
    result['by_source']={k:counts_metrics(v) for k,v in by_source.items()}
    result['by_track']={k:counts_metrics(v) for k,v in by_track.items()}
    measured=[x['foreground_iou'] for x in result['by_source'].values() if x['foreground_iou'] is not None]
    result['worst_drive_iou']=min(measured) if measured else None
    left=[x['left_edge_recall'] for x in result['by_source'].values() if x['left_edge_pixels']>=50 and x['left_edge_recall'] is not None]
    result['worst_drive_left_edge_recall']=min(left) if left else None
    values=[result.get(k) for k in ['foreground_iou','left_edge_recall','worst_drive_iou','worst_drive_left_edge_recall']]
    result['selection_score']=min(values) if all(x is not None for x in values) else None
    return result


def load_model(checkpoint,device):
    return load_segmentation_model(str(checkpoint),device)


def group_regressions(baseline,candidate,tolerance=.01):
    regressions=[]
    for key,before in baseline['by_source'].items():
        after=candidate['by_source'].get(key,{})
        metrics=['foreground_iou']
        if before.get('left_edge_pixels',0)>=50:metrics.append('left_edge_recall')
        for metric in metrics:
            old,new=before.get(metric),after.get(metric)
            if old is not None and (new is None or new<old-tolerance):
                regressions.append({'source_sha256':key,'metric':metric,'baseline':old,'candidate':new})
    return regressions


def train_candidates(manifest,init_checkpoint,output_dir,*,learning_rates=(1e-4,3e-4),epochs=10,batch_size=6,
                     max_minutes=30,patience=3,epsilon=.002,target=.8,seed=20261205,device_name='auto',size=(512,256),loss_modes=None,baseline_checkpoint=None,require_validation_before_test=False,model_architecture="existing",balance_lane_count=False,horizontal_flip_probability=0.,stop_on_target=True):
    manifest=Path(manifest).resolve();init_checkpoint=Path(init_checkpoint).resolve();out=Path(output_dir).resolve()
    if out.exists():raise ValueError('Candidate output already exists; preserve earlier attempts')
    if not init_checkpoint.is_file():raise ValueError('Initial checkpoint missing')
    if epochs<1 or batch_size<1 or not np.isfinite(max_minutes) or max_minutes<=0 or patience<1 or not np.isfinite(epsilon) or epsilon<0 or not 0<target<=1:raise ValueError('Invalid bounded training parameters')
    if len(learning_rates)>3 or not learning_rates or any(not np.isfinite(lr) or lr<=0 for lr in learning_rates):raise ValueError('Use one to three positive learning rates')
    if any(n<32 or n%4 for n in size):raise ValueError('Image dimensions must be multiples of four, at least 32')
    if model_architecture not in ['existing','rgb_refine_v1','rgb_refine_joint_v1']:raise ValueError('Unsupported candidate architecture')
    loss_modes=tuple(loss_modes) if loss_modes is not None else ('weighted_ce',)*len(learning_rates)
    if len(loss_modes)!=len(learning_rates) or any(mode not in LOSS_MODES for mode in loss_modes):raise ValueError('One supported loss mode is required per learning rate')
    baseline_checkpoint=Path(baseline_checkpoint).resolve() if baseline_checkpoint is not None else init_checkpoint
    if not baseline_checkpoint.is_file():raise ValueError('Comparison baseline checkpoint missing')
    data,splits=validate_manifest(manifest)
    readiness={'train_frames':len(splits['train']),'val_frames':len(splits['val']),'test_frames':len(splits['test']),
               'val_drives':len({x['source_sha256'] for x in splits['val']}),'test_drives':len({x['source_sha256'] for x in splits['test']})}
    if readiness['train_frames']<100 or readiness['val_frames']<20 or readiness['test_frames']<20 or readiness['val_drives']<2 or readiness['test_drives']<2:
        raise ValueError('Pilot dataset is too small: need 100 train, 20 val/test frames and two val/test drives')
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.set_num_threads(2)
    if device_name=='auto':device_name='mps' if torch.backends.mps.is_available() else ('cuda' if torch.cuda.is_available() else 'cpu')
    device=torch.device(device_name)
    datasets={k:GeometryDataset(manifest.parent,v,size,horizontal_flip_probability if k=='train' else 0.,seed) for k,v in splits.items()}
    generator=torch.Generator().manual_seed(seed)
    sampler=lane_count_sampler(splits['train'],generator) if balance_lane_count else None
    source_groups={s['source_sha256']:s.get('lane_count') for s in splits['train']}
    loaders={k:DataLoader(v,batch_size=batch_size,shuffle=k=='train' and sampler is None,
                         sampler=sampler if k=='train' else None,num_workers=0,
                         generator=generator if k=='train' else None) for k,v in datasets.items()}
    counts=np.zeros(3,np.int64)
    for _,mask,_,_,_ in datasets['train']:
        for c in range(3):counts[c]+=int((mask==c).sum())
    if counts[1:].sum()==0:raise ValueError('Training split contains no foreground')
    weights=np.where(counts>0,1/np.sqrt(np.maximum(counts,1)),0);weights=weights/weights.sum()*3
    init_hash=sha256(init_checkpoint)
    baseline_hash=sha256(baseline_checkpoint)
    baseline_model=load_model(baseline_checkpoint,device)
    if baseline_model.checkpoint_sha256!=baseline_hash:raise RuntimeError('Baseline checkpoint changed while loading')
    baseline=evaluate(baseline_model,loaders['val'],device)
    if baseline['selection_score'] is None:raise ValueError('Validation has no measured left edge or foreground')
    del baseline_model
    initial_validation=baseline
    if init_checkpoint!=baseline_checkpoint:
        initial_model=load_model(init_checkpoint,device)
        if initial_model.checkpoint_sha256!=init_hash:raise RuntimeError('Initial checkpoint changed during baseline evaluation')
        initial_validation=evaluate(initial_model,loaders['val'],device)
        del initial_model
    out.mkdir(parents=True)
    config={'schema':SCHEMA,'manifest':str(manifest),'manifest_sha256':sha256(manifest),'init_checkpoint':str(init_checkpoint),
            'init_checkpoint_sha256':init_hash,'baseline_checkpoint':str(baseline_checkpoint),'baseline_checkpoint_sha256':baseline_hash,
            'model_architecture':model_architecture,'freeze_base_for_refinement':model_architecture=='rgb_refine_v1','balance_lane_count':balance_lane_count,
            'augmentation':{'horizontal_flip_probability':horizontal_flip_probability,'split':'train','stage':'after_resize','boundary_id_rule':'lane_count+2-id','seed':seed},'stop_on_target':stop_on_target,
            'training_frames_by_lane_count':dict(Counter(s.get('lane_count') for s in splits['train'])),'loss_modes':list(loss_modes),'require_validation_before_test':require_validation_before_test,'device':str(device),'torch_version':torch.__version__,
            'trainer_sha256':sha256(Path(__file__).resolve()),'model_source_sha256':sha256(ROOT/'perception/models/segmentation_model.py'),'loss_source_sha256':sha256(ROOT/'training/utils/segmentation_loss.py'),
            'learning_rates':list(learning_rates),'epochs_max':epochs,'batch_size':batch_size,'max_minutes':max_minutes,'patience':patience,
            'epsilon':epsilon,'target_selection_score':target,'seed':seed,'size':list(size),'train_class_pixels':counts.tolist(),'class_weights':weights.tolist()}
    config['dataset_readiness']=readiness
    (out/'config.json').write_text(json.dumps(config,indent=2)+'\n')
    (out/'baseline_validation.json').write_text(json.dumps(baseline,indent=2)+'\n')
    started=time.monotonic();runs=[];best=None;stop_reason='max_candidates'
    for n,(lr,loss_mode) in enumerate(zip(learning_rates,loss_modes)):
        if time.monotonic()-started>=max_minutes*60:stop_reason='runtime_budget';break
        torch.manual_seed(seed);generator.manual_seed(seed)
        datasets['train'].reset_augmentation(seed)
        stop_reason='max_epochs'
        model=load_model(init_checkpoint,device)
        if model.checkpoint_sha256!=init_hash:raise RuntimeError('Initial checkpoint changed between candidates')
        if model_architecture in ['rgb_refine_v1','rgb_refine_joint_v1']:
            model=refinement_candidate(model,freeze_base=model_architecture=='rgb_refine_v1')
        optimizer=torch.optim.Adam([p for p in model.parameters() if p.requires_grad],lr=lr)
        criterion=SegmentationLoss(loss_mode,torch.tensor(weights,dtype=torch.float32,device=device))
        directory=out/f'candidate_{n+1}';directory.mkdir();history=[];best_score=-1.;stale=0;candidate_best=None;best_eligible=False
        for epoch in range(1,epochs+1):
            model.train();loss_sum=0.;examples=0;draw_counts=Counter()
            for images,masks,ids,sources,_ in loaders['train']:
                if time.monotonic()-started>=max_minutes*60:break
                if balance_lane_count:draw_counts.update(source_groups[source] for source in sources)
                images=images.to(device);masks=masks.to(device)
                optimizer.zero_grad();logits=model(images)
                loss=criterion(logits,masks,ids.to(device) if loss_mode=='uniform_ce_iou_boundary' else None)
                if not torch.isfinite(loss):raise ValueError('Training loss became nonfinite')
                loss.backward();optimizer.step();loss_sum+=float(loss.item())*len(images);examples+=len(images)
            if not examples:stop_reason='runtime_budget';break
            metrics=evaluate(model,loaders['val'],device);score=metrics['selection_score']
            if score is None:raise ValueError('Validation metric became unmeasured')
            eligible=score>=target and score>baseline['selection_score']+epsilon and not group_regressions(baseline,metrics)
            row={'epoch':epoch,'sampled_lane_counts':dict(draw_counts),'train_loss':loss_sum/examples,'validation':metrics,'validation_eligible':bool(eligible),'elapsed_s':time.monotonic()-started}
            history.append(row)
            print(f'candidate {n+1} loss={loss_mode} lr={lr:g} epoch={epoch}: val IoU={metrics["foreground_iou"]:.4f}, left recall={metrics["left_edge_recall"]:.4f}, worst drive={metrics["worst_drive_iou"]:.4f}',flush=True)
            if (eligible and not best_eligible) or (eligible==best_eligible and score>best_score+epsilon):
                best_score=score;best_eligible=bool(eligible);stale=0;candidate_best=row
                temp=directory/'candidate.tmp';torch.save(segmentation_checkpoint_payload(model),temp);temp.replace(directory/'candidate.pt')
            else:stale+=1
            (directory/'history.json').write_text(json.dumps(history,indent=2)+'\n')
            if eligible and stop_on_target:stop_reason='validation_target';break
            if stale>=patience:stop_reason='patience';break
            if time.monotonic()-started>=max_minutes*60:stop_reason='runtime_budget';break
        if candidate_best:
            result={'candidate':n+1,'learning_rate':lr,'loss_mode':loss_mode,'model_architecture':model_architecture,'trainable_parameters':sum(p.numel() for p in model.parameters() if p.requires_grad),'checkpoint':str(directory/'candidate.pt'),'best':candidate_best,'stop_reason':stop_reason}
            runs.append(result)
            if best is None or (candidate_best['validation_eligible'] and not best['best']['validation_eligible']) or (candidate_best['validation_eligible']==best['best']['validation_eligible'] and candidate_best['validation']['selection_score']>best['best']['validation']['selection_score']+epsilon):best=result
        del model
        if best and best['best']['validation_eligible'] and stop_on_target:break
    result={'schema':SCHEMA,'baseline_validation':baseline,'initial_validation':initial_validation,'runs':runs,'best':best,'stop_reason':stop_reason,'elapsed_s':time.monotonic()-started,'initial_checkpoint_changed':sha256(init_checkpoint)!=init_hash,'active_checkpoint_changed':sha256(baseline_checkpoint)!=baseline_hash}
    if best:result['selected_checkpoint_sha256']=sha256(Path(best['checkpoint']))
    test_allowed=bool(best) and (not require_validation_before_test or best['best']['validation_eligible'])
    result['test_evaluation']='selected_once' if test_allowed else 'deferred_validation_not_eligible'
    if test_allowed:
        chosen=load_model(best['checkpoint'],device)
        if chosen.checkpoint_sha256!=result['selected_checkpoint_sha256']:raise RuntimeError('Selected checkpoint changed before test')
        test=evaluate(chosen,loaders['test'],device)
        base=load_model(baseline_checkpoint,device)
        if base.checkpoint_sha256!=baseline_hash:raise RuntimeError('Baseline checkpoint changed before held-out comparison')
        baseline_test=evaluate(base,loaders['test'],device)
        result.update(test=test,baseline_test=baseline_test,
                      validation_group_regressions=group_regressions(baseline,best['best']['validation']),test_group_regressions=group_regressions(baseline_test,test))
        result['offline_candidate_ready']=bool(best['best']['validation']['selection_score']>=target and best['best']['validation']['selection_score']>baseline['selection_score']+epsilon and test['selection_score'] is not None and test['selection_score']>=target and not result['validation_group_regressions'] and not result['test_group_regressions'])
    else:result['offline_candidate_ready']=False
    if result['active_checkpoint_changed'] or result['initial_checkpoint_changed']:raise RuntimeError('Protected checkpoint changed externally during training')
    (out/'result.json').write_text(json.dumps(result,indent=2)+'\n')
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest',type=Path,required=True);p.add_argument('--init-checkpoint',type=Path,required=True);p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--learning-rates',type=float,nargs='+',default=[1e-4,3e-4]);p.add_argument('--epochs',type=int,default=10);p.add_argument('--batch-size',type=int,default=6)
    p.add_argument('--max-minutes',type=float,default=30);p.add_argument('--patience',type=int,default=3);p.add_argument('--epsilon',type=float,default=.002)
    p.add_argument('--target',type=float,default=.8);p.add_argument('--seed',type=int,default=20261205);p.add_argument('--device',default='auto')
    p.add_argument('--loss-modes',nargs='+',choices=LOSS_MODES)
    p.add_argument('--baseline-checkpoint',type=Path)
    p.add_argument('--require-validation-before-test',action='store_true')
    p.add_argument('--model-architecture',choices=['existing','rgb_refine_v1','rgb_refine_joint_v1'],default='existing')
    p.add_argument('--balance-lane-count',action='store_true')
    p.add_argument('--horizontal-flip-probability',type=float,default=0.)
    p.add_argument('--continue-after-target',action='store_true')
    args=p.parse_args()
    try:result=train_candidates(args.manifest,args.init_checkpoint,args.output_dir,learning_rates=args.learning_rates,epochs=args.epochs,batch_size=args.batch_size,max_minutes=args.max_minutes,patience=args.patience,epsilon=args.epsilon,target=args.target,seed=args.seed,device_name=args.device,loss_modes=args.loss_modes,baseline_checkpoint=args.baseline_checkpoint,require_validation_before_test=args.require_validation_before_test,model_architecture=args.model_architecture,balance_lane_count=args.balance_lane_count,horizontal_flip_probability=args.horizontal_flip_probability,stop_on_target=not args.continue_after_target)
    except (ValueError,OSError,RuntimeError) as exc:p.exit(1,f'Candidate training failed: {exc}\n')
    print(json.dumps({k:result[k] for k in ['stop_reason','offline_candidate_ready','elapsed_s']},indent=2))
if __name__=='__main__':main()
