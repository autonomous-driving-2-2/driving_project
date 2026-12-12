import sys,json,math,yaml
import numpy as np
sys.path.insert(0,'/home/misys/team_pp_test/mppi_planner')
from environment import World
from path_guard import PathGuard
d=json.load(open(sys.argv[1] if len(sys.argv)>1 else '/tmp/forward_snapshot.json'));cfg=yaml.safe_load(open('/home/misys/team_pp_test/mppi_planner/config.yaml'))
cfg['track']['race_stack']='/home/misys/team_pp_test'
pc=cfg['planner'];world=World(cfg['sim'],cfg['track'],k_raceline=pc['k_raceline'],rl_spacing=pc['rl_spacing'],rl_start=pc['rl_start'])
obs=world.observe(d['pose'],d['odom'][:2],np.array(d['scan']['ranges']),np.tile(d['command'],(3,1)),np.zeros(2))
g=PathGuard(world,cfg['tracking_speed']);g.prepare(obs)
p=np.array(d['path'])[:,:2];xy=(p-g.base)@g.rotation
s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(p,axis=0),axis=1))]
heading=np.arctan2(np.diff(xy[:,1]),np.diff(xy[:,0]));dh=np.arctan2(np.sin(np.diff(heading)),np.cos(np.diff(heading)))
print('base clearance',g.distances(g.base[None]),'first local points',xy[:10].round(3).tolist())
print('path length',s[-1],'first heading degrees',np.degrees(heading[:8]).round(1).tolist(),'max heading jump',np.degrees(abs(dh).max()))
offset=np.array([-.29,-.15,0,.15,.30,.4351]);body=g.base+offset[:,None]*g.rotation[:,0]
print('body clearance',g.distances(body).round(3).tolist())
np.savez('/tmp/forward_obs.npz',**obs)
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(8,8))
points=g.obstacle_tree.data if g.obstacle_tree is not None else np.empty((0,2))
pl=(points-g.base)@g.rotation
ax.scatter(pl[:,0],pl[:,1],s=3,color='black',label='raw lidar')
ax.plot(xy[:,0],xy[:,1],'.-',label='local path')
ax.add_patch(plt.Rectangle((-.29,-.1016),.58,.2032,fill=False,color='red'))
ax.arrow(0,0,.6,0,width=.025,color='red');ax.scatter([.4351],[0],color='orange',label='controller nose')
ax.set(xlim=(-2,5),ylim=(-3.5,3.5),aspect='equal',xlabel='forward (m)',ylabel='left (m)');ax.legend();ax.grid()
fig.savefig('/tmp/forward_geometry.png',dpi=130)
