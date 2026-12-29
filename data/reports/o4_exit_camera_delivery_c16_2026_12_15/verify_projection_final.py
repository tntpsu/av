from pathlib import Path
import hashlib,importlib.util,json,sys
import numpy as np
D=Path(__file__).resolve().parent;sys.path.insert(0,str((D/'repo').resolve()))
spec=importlib.util.spec_from_file_location('projection_exact_reference',D/'projection-reference/lane_geometry.py');old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
from perception import lane_geometry as new
rng=np.random.default_rng(20261215);checked=0
for i in range(300):
 g=np.array([0.,1.,-0.]) if i<2 else np.array([rng.uniform(-.1,.1),1.,rng.uniform(-.1,.1)]);g/=np.linalg.norm(g)
 c=new.Calibration(640,480,float(rng.uniform(70,110)),float(rng.uniform(60,95)));ctx=new._ProjectionConstants(c,g,with_jacobian=True)
 points=rng.normal(size=(2+i%83,3));points[:,2]=rng.uniform(-1,80,len(points))
 for off,heading in [(-0.,-0.),(0.,0.),(float(rng.uniform(-5,5)),float(rng.uniform(-.3,.3)))]:
  for jac in [False,True]:
   for pp in [points,points[::-1]]:
    a=old.project(pp,c,g,off,heading,with_pose_jacobian=jac);b=new.project(pp,c,g,off,heading,with_pose_jacobian=jac,_prepared=ctx)
    aa=a if jac else (a,);bb=b if jac else (b,)
    for x,y in zip(aa,bb):assert np.array_equal(x.view(np.uint64),y.view(np.uint64)),(i,jac,off,heading)
    checked+=1
result=dict(status='PASS',bit_exact_projection_cases=checked,reused_context_and_signed_zero_exercised=True,reference_sha256=hashlib.sha256((D/'projection-reference/lane_geometry.py').read_bytes()).hexdigest(),current_sha256=hashlib.sha256((D/'repo/perception/lane_geometry.py').read_bytes()).hexdigest())
(D/'projection-final-parity.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
