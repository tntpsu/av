"""Conservative image-support bounds for the existing junction cost gate.

This cannot accept a hypothesis. It skips optimization only if a bounding
volume proves that the hypothesis cannot pass the unchanged visible-paint
95th-percentile residual within the unchanged prior-cost region.
"""
import math
import numpy as np
from perception.lane_geometry import body_rotation
from perception.lane_state import wrap_angle


def add(a,b):
    return np.nextafter(a[0]+b[0],-np.inf),np.nextafter(a[1]+b[1],np.inf)


def mul(a,b):
    aa,ab,ba,bb=a[0]*b[0],a[0]*b[1],a[1]*b[0],a[1]*b[1]
    return np.nextafter(np.minimum(np.minimum(aa,ab),np.minimum(ba,bb)),-np.inf),np.nextafter(np.maximum(np.maximum(aa,ab),np.maximum(ba,bb)),np.inf)


class PixelSupportBound:
    def __init__(self,calibration,gravity,prior,map_heading,offset_bounds,*,cost_limit,pixel_limit):
        self.calibration=calibration;self.pixel_limit=pixel_limit
        radius=math.sqrt(cost_limit)
        d_radius=radius*max(.05,prior.position_sigma_m)
        h_radius=radius*max(.005,prior.heading_sigma_rad)
        center=wrap_angle(prior.body_heading_world_right_rad-map_heading)
        lo,hi=max(-.35,center-h_radius),min(.35,center+h_radius)
        if abs(center)+h_radius>=math.pi:lo,hi=-.35,.35
        slack=256*np.finfo(float).eps*(1+abs(prior.road_offset_right_m)+d_radius)
        self.d=(max(offset_bounds[0],prior.road_offset_right_m-d_radius)-slack,
                min(offset_bounds[1],prior.road_offset_right_m+d_radius)+slack)
        self.empty=lo>hi or self.d[0]>self.d[1]
        self.unknown=not np.isfinite([lo,hi,*self.d]).all()
        self.sine=(np.nextafter(math.sin(lo),-np.inf),np.nextafter(math.sin(hi),np.inf))
        cosines=[math.cos(lo),math.cos(hi)]
        self.cosine=(np.nextafter(min(cosines),-np.inf),np.nextafter(1. if lo<=0<=hi else max(cosines),np.inf))
        rotation=body_rotation(gravity,0.)
        self.right,self.up,self.forward=rotation
        mount=np.array([0.,calibration.mount_height_m,0.])
        self.mount=(rotation@mount)@rotation
        self.fx=calibration.width/(2*np.tan(np.deg2rad(calibration.horizontal_fov_deg/2)))
        self.fy=calibration.height/(2*np.tan(np.deg2rad(calibration.vertical_fov_deg/2)))

    def possible(self,geometry,pixels):
        pixels=np.asarray(pixels,float)
        if self.unknown:return np.ones(len(pixels),bool)
        if self.empty:return np.zeros(len(pixels),bool)
        low,high=np.min(geometry,axis=0),np.max(geometry,axis=0)
        x=(low[0]-self.d[1],high[0]-self.d[0]);z=(low[2],high[2]);y=(low[1]-self.calibration.ride_height_m,high[1]-self.calibration.ride_height_m)
        u=add(mul(x,self.cosine),mul(z,(-self.sine[1],-self.sine[0])))
        v=add(mul(x,self.sine),mul(z,self.cosine))
        camera=[]
        scale=1+float(np.max(np.abs(geometry)))+max(abs(self.d[0]),abs(self.d[1]))+self.calibration.ride_height_m+self.calibration.mount_height_m
        error=256*np.finfo(float).eps*scale
        for j in range(3):
            q=add(add(mul(u,(self.right[j],self.right[j])),mul(y,(self.up[j],self.up[j]))),mul(v,(self.forward[j],self.forward[j])))
            camera.append((q[0]-self.mount[j]-error,q[1]-self.mount[j]+error))
        cx,cy,cz=camera
        if not np.isfinite(np.r_[cx,cy,cz]).all():return np.ones(len(pixels),bool)
        if cz[1]<=.5:return np.zeros(len(pixels),bool)
        # Cover roundoff in the original projection AND segment-distance code.
        roundoff=4096*np.finfo(float).eps*max(1.,self.calibration.width,self.calibration.height,
            2*max(abs(q) for pair in camera for q in pair)*max(self.fx,self.fy))
        tolerance=self.pixel_limit+roundoff
        ny=((self.calibration.height/2-pixels[:,1]-tolerance)/self.fy,
            (self.calibration.height/2-pixels[:,1]+tolerance)/self.fy)
        crossing=(ny[0]<=0)&(ny[1]>=0)
        ny=(np.where(crossing,1.,ny[0]),np.where(crossing,1.,ny[1]))
        row_z=mul(cy,(np.nextafter(1/ny[1],-np.inf),np.nextafter(1/ny[0],np.inf)))
        zlo=np.maximum(np.maximum(row_z[0],cz[0]),.5);zhi=np.minimum(row_z[1],cz[1])
        valid=zlo<=zhi
        zlo=np.where(valid,zlo,1.);zhi=np.where(valid,zhi,1.)
        projected=mul(cx,(np.nextafter(1/zhi,-np.inf),np.nextafter(1/zlo,np.inf)))
        left=np.nextafter(self.calibration.width/2+projected[0]*self.fx,-np.inf)
        right=np.nextafter(self.calibration.width/2+projected[1]*self.fx,np.inf)
        return crossing | (valid & (left<=pixels[:,0]+tolerance)&(right>=pixels[:,0]-tolerance))


def hypothesis_possible(left,right,*,pixel_limit):
    possible=np.r_[left,right]
    if not len(possible):return False
    # Combined sides, exactly as the existing p95 support gate. A single
    # outlier can be censored by that percentile; do not reject it per-side.
    lower=np.where(possible,0.,np.nextafter(float(pixel_limit),np.inf))
    return bool(np.percentile(lower,95)<=pixel_limit)
