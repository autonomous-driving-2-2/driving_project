import sys
sys.path.insert(0,'/home/misys/team_pp_test/mppi_planner')
import numpy as np
from kinematic_path import drivable,resample,curvature
class Guard:
    base=np.zeros(2);rotation=np.eye(2)
    def distances(self,p):return np.ones(len(p))*100
g=Guard();path=np.array([[0,0],[.01,.3],[1,.4],[3,.6],[5,1.]])
q=drivable(g,path);assert q is not None
xy,s=resample(q);assert np.max(curvature(xy,s))<1.21
assert abs(np.arctan2(q[1,1],q[1,0]))<.15
class Wall(Guard):
    def distances(self,p):return np.abs(p[:,0]-2)
assert drivable(Wall(),np.array([[0,0],[1,0],[3,0],[5,0]])) is None
assert drivable(g,np.zeros((3,2))) is None
assert drivable(g,np.array([[0,0],[-1,0],[-3,0]])) is None
print('PASS heading connection, curvature bound, swept-body wall rejection, degenerate/backward path rejection')
