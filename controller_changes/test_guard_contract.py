import sys
sys.path.insert(0,'/home/misys/team_pp_test/mppi_planner')
from types import SimpleNamespace
import numpy as np
import torch
from scipy.ndimage import distance_transform_edt
from path_guard import PathGuard
def make_guard(blocked):
    occupancy=np.ones((100,100))
    if blocked:occupancy[:,50]=0
    grid=distance_transform_edt(occupancy)*.1 if blocked else np.full((100,100),10.)
    world=SimpleNamespace(offset=.27,map=SimpleNamespace(dt=torch.tensor(grid),res=.1,ox=-5.,oy=-5.,h=100,w=100))
    g=PathGuard(world);g.failure_saved=True
    return g
obs=dict(v0=0.,lidar_pose=np.array([-1.73,0.,0.]),raw_scan=np.full(1080,30.),raw_angles=np.linspace(-2.35,2.35,1080),
         rl=np.stack([np.linspace(-.5,6.,16),np.zeros(16),np.ones(16)],axis=-1))
xy=np.array([[.4,0],[1.,0],[2.,0],[3.,0],[4.,0]])
g=make_guard(False);out,v=g.select(xy,np.ones(5),None,None,obs)
assert g.last_mode=='validated_mean' and v[-1]==0 and max(v)<=g.speed_policy.p['max_speed']
g=make_guard(True);out,v=g.select(xy,np.ones(5),None,None,obs)
assert g.last_mode.startswith('no_safe_path') and np.all(v==0)
assert not g.valid(np.vstack([g.base,g.to_map(xy)]))
print('PASS valid output retained, wall-crossing segments rejected, disconnected route returns explicit zero-speed hold')
