import sys,numpy as np
sys.path.insert(0,'/home/misys/team_pp_test/mppi_planner')
from tracking_speed import TrackingSpeed
p=TrackingSpeed()
straight=np.array([[0.,0.],[10.,0.]])
xy,v,k=p.profile(straight,3.)
assert np.isclose(v.max(),3.) and v[-1]==0
theta=np.linspace(0,np.pi/2,25)
arc=np.stack([np.sin(theta),1-np.cos(theta)],axis=1)
_,vc,kc=p.profile(arc,2.)
assert vc.max()<=np.sqrt(3.)+.03 and vc.max()<v.max()
corner=np.vstack([np.array([[0.,0.],[5.,0.]]),arc[1:]+[5.,0.]])
xy,v,k=p.profile(corner,3.)
assert np.any((xy[:,0]<4.5)&(xy[:,1]<.001)&(v<2.8)),'must brake before the curve'
ds=np.linalg.norm(np.diff(xy,axis=0),axis=1)
assert np.all(v[:-1]**2-v[1:]**2<=2*p.p['braking']*ds+1e-7)
assert np.all(v[1:]**2-v[:-1]**2<=2*p.p['acceleration']*ds+1e-7)
_,v0,_=p.profile(straight,0.)
assert v0[0]==0 and v0[1]>0 and v0.max()==3
_,short,_=p.profile(np.array([[0.,0.],[.02,0.]]),0.)
assert np.all(short==0)
print('PASS straight reaches cap, curvature slows, pre-corner braking, acceleration/braking envelope, endpoint stop, startup, short hold')
