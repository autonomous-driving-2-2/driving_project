"""Forward-only curvature lattice fallback; original simulator is untouched."""
import heapq,time,math
import numpy as np
from scipy.spatial import cKDTree
from kinematic_path import resample

def route(guard,guide,budget=.10):
    if guide is None or len(guide)<2:return None
    start=np.r_[guard.base,math.atan2(guard.rotation[1,0],guard.rotation[0,0])]
    target=guide[-1];res=guard.map.res
    origin=np.array([guard.map.ox,guard.map.oy])
    lo=np.maximum(np.floor((np.min(guide,axis=0)-1.5-origin)/res).astype(int),0)
    hi=np.minimum(np.ceil((np.max(guide,axis=0)+1.5-origin)/res).astype(int),[guard.map.w-1,guard.map.h-1])
    yy,xx=np.mgrid[lo[1]:hi[1]+1,lo[0]:hi[0]+1]
    clearance=guard.grid[yy,xx]-math.sqrt(2)*res
    if guard.obstacle_tree is not None:
        cells=np.column_stack([xx.ravel(),yy.ravel()])
        obstacle=guard.obstacle_tree.query(origin+(cells+.5)*res)[0].reshape(xx.shape)-res/math.sqrt(2)
        clearance=np.minimum(clearance,obstacle)
    def distances(points):
        ij=np.floor((points-origin)/res).astype(int)-lo
        valid=(ij[...,0]>=0)&(ij[...,1]>=0)&(ij[...,0]<clearance.shape[1])&(ij[...,1]<clearance.shape[0])
        out=np.zeros(valid.shape);idx=ij[valid];out[valid]=clearance[idx[:,1],idx[:,0]]
        return out
    offsets=np.array([-.29,-.15,0,.15,.30,.4351])
    initial=distances(start[:2]+offsets[:,None]*np.array([math.cos(start[2]),math.sin(start[2])])).min()
    if initial<=.001:return None
    required=min(.14,max(.001,initial-.005))
    curves=np.array([-1.20,-.8,-.4,0.,.4,.8,1.20]);steps=np.array([.10,.20,.30])
    curvature=curves[:,None];distance=steps[None,:]
    def key(st):return (int(round(st[0]/.12)),int(round(st[1]/.12)),int(round(st[2]/(math.pi/18)))%36)
    states=[start];parents=[-1];segments=[None];prev_curve=[0.];costs=[0.]
    startkey=key(start);bestcost={startkey:0.};closed=set()
    queue=[(float(np.linalg.norm(start[:2]-target)),0)]
    reference=cKDTree(resample(guide,.1)[0]);best=0;best_h=float(np.linalg.norm(start[:2]-target));result=None
    deadline=time.perf_counter()+budget
    while queue and time.perf_counter()<deadline and len(states)<6000:
        _,idx=heapq.heappop(queue);state=states[idx];k=key(state)
        if k in closed:continue
        closed.add(k);yaw=state[2]
        if np.linalg.norm(state[:2]-target)<.35:result=idx;break
        angles=yaw+curvature*distance
        den=np.where(np.abs(curvature)<1e-8,1.,curvature)
        x=state[0]+np.where(np.abs(curvature)<1e-8,distance*np.cos(yaw),(np.sin(angles)-np.sin(yaw))/den)
        y=state[1]+np.where(np.abs(curvature)<1e-8,distance*np.sin(yaw),(-np.cos(angles)+np.cos(yaw))/den)
        points=np.stack([x,y],axis=-1);directions=np.stack([np.cos(angles),np.sin(angles)],axis=-1)
        body=points[:,:,None,:]+directions[:,:,None,:]*offsets[None,None,:,None]
        clear=distances(body).min((1,2))
        away=np.linalg.norm(points-start[:2],axis=-1)
        margin=required+(.14-required)*np.clip(away/.8,0,1)
        valid=np.all(distances(body).min(2)>=margin,axis=1)
        ends=points[:,-1];deviation=reference.query(ends)[0]
        for j in np.flatnonzero(valid):
            end=np.r_[ends[j],math.atan2(math.sin(angles[j,-1]),math.cos(angles[j,-1]))]
            nk=key(end)
            if nk in closed:continue
            ng=costs[idx]+.30*(1+1.5*deviation[j])+.04*abs(curves[j]-prev_curve[idx])+.02/(clear[j]+.05)
            if ng>=bestcost.get(nk,float('inf')):continue
            h=float(np.linalg.norm(end[:2]-target));new=len(states)
            bestcost[nk]=ng;states.append(end);parents.append(idx);segments.append(points[j]);prev_curve.append(curves[j]);costs.append(ng)
            heapq.heappush(queue,(ng+1.3*h,new))
            if h<best_h:best_h=h;best=new
    if result is None:
        if best_h>np.linalg.norm(start[:2]-target)-2.0:return None
        result=best
    pieces=[]
    while parents[result]>=0:
        pieces.append(segments[result]);result=parents[result]
    return np.vstack([start[:2],*pieces[::-1]]) if pieces else None
