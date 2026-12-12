import sys,time,json,math
sys.path.insert(0,'/home/misys/team_pp_test/mppi_planner')
import numpy as np
from planner import load
world,planner,pp,cfg=load(race_stack='/home/misys/team_pp_test')
d=json.load(open('/tmp/mppi_stop_v18_1.json'));x,y,yaw,_,_=d['pose']
origin=np.array([x+.27*np.cos(yaw),y+.27*np.sin(yaw)])
rel=np.array(d['obstacles'])-origin
angles=np.arctan2(rel[:,1],rel[:,0])-yaw;angles=np.arctan2(np.sin(angles),np.cos(angles))
scan=np.full(1080,30.);idx=np.rint((angles+2.35)/4.7*1079).astype(int)
for i,r in zip(idx,np.linalg.norm(rel,axis=1)):
    if 0<=i<1080:scan[i]=min(scan[i],r)
obs=world.observe((x,y,yaw),(0,0),scan,np.zeros((3,2)),np.zeros(2))
g=planner.guard;g.prepare(obs)
bad=np.array(d['path']);assert not g.valid(bad[:,:2]),'wall crossing must be rejected'
t=time.perf_counter();xy,v=g.select(g.to_local(bad[1:,:2]),bad[1:,2],None,None,obs)
print('mode',g.last_mode,'ms',1000*(time.perf_counter()-t),'points',len(xy),'speedmax',max(v))
candidate=np.vstack([g.base,g.to_map(xy)])
if max(v)>0:assert g.valid(candidate),'nonzero-speed output must pass validation'
else:assert g.last_mode=='no_safe_path'
print('PASS blocked reference rejected; selected output validated or explicit hold')
np.savez('/tmp/guard_replay.npz',path=candidate,speeds=v)
