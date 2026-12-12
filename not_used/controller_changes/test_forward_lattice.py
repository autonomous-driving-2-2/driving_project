import sys
sys.path.insert(0,'/home/misys/team_pp_test/mppi_planner')
import numpy as np
from types import SimpleNamespace
from forward_lattice import route
exec(open('/tmp/forward_lattice.py').read())
class Guard:
    map=SimpleNamespace(res=.04,ox=-2.,oy=-4.,w=200,h=200)
    base=np.array([0.,0.]);rotation=np.eye(2);obstacle_tree=None
    grid=np.full((200,200),10.)
g=Guard();p=route(g,np.array([[0,0],[2,0],[4,0]]),.1)
assert p is not None and np.linalg.norm(p[-1]-[4,0])<.35
assert np.all(np.diff(p[:,0])>0)
yy,xx=np.mgrid[:200,:200];g.grid=np.abs(-2+(xx+.5)*.04-1.)
assert route(g,np.array([[0,0],[2,0],[4,0]]),.1) is None
print('PASS forward goal reach and continuous blocking-wall rejection')
