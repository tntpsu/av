"""Exact representational limits of nearest-resized binary paint masks.

A diagnostic only: this never changes a model, evaluation floor or driving gate.
"""
import cv2
import numpy as np


def nearest_mask_iou_ceiling(truth,model_size_hw,*,hood_start_ratio=.8):
    truth=np.asarray(truth,dtype=bool)
    if truth.ndim!=2 or not truth.size:raise ValueError('Expected nonempty two-dimensional paint truth')
    if len(model_size_hw)!=2 or any(isinstance(v,bool) or not isinstance(v,(int,np.integer)) or not 1<=v<=2048 for v in model_size_hw):
        raise ValueError('Invalid model grid')
    if not np.isfinite(hood_start_ratio) or not 0<=hood_start_ratio<=1:raise ValueError('Invalid hood ratio')
    h,w=map(int,model_size_hw);height,width=truth.shape
    if truth.size>4096**2:raise ValueError('Native image exceeds diagnostic size limit')
    # Exactly the same nearest-neighbour mapping used by the inference pipeline.
    owner=cv2.resize(np.arange(h*w,dtype=np.float32).reshape(h,w),(width,height),interpolation=cv2.INTER_NEAREST).astype(np.int64)
    area=np.bincount(owner.ravel(),minlength=h*w)
    hits=np.bincount(owner.ravel(),weights=truth.ravel(),minlength=h*w)
    total=int(truth.sum())
    if total==0:return dict(measurable=False,max_iou_pct=None,truth_pixels=0,selected_model_pixels=0)
    eligible=(np.arange(h*w)//w<int(h*hood_start_ratio))&(hits>0)&(area>0)
    selected=np.flatnonzero(eligible)
    if not len(selected):return dict(measurable=True,max_iou_pct=0.,truth_pixels=total,selected_model_pixels=0)
    selected=selected[np.argsort(-hits[selected]/area[selected],kind='stable')]
    # IoU=TP/(totalTruth+FP). At optimum r, a cell is included exactly when
    # hits > r*(area-hits), equivalently hits/area > r/(1+r). Thus some prefix
    # sorted by coverage is optimal (ties may be included in either order).
    tp=np.cumsum(hits[selected]);fp=np.cumsum(area[selected]-hits[selected]);iou=tp/(total+fp);best=int(np.argmax(iou))
    return dict(measurable=True,max_iou_pct=100*float(iou[best]),truth_pixels=total,selected_model_pixels=best+1)
