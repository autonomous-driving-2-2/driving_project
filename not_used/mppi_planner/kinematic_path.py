"""Forward heading connection and swept-body checks for local paths."""
import numpy as np

def resample(xy,spacing=.10):
    xy=np.asarray(xy,dtype=float)
    xy=xy[np.r_[True,np.linalg.norm(np.diff(xy,axis=0),axis=1)>1e-5]]
    if len(xy)<2:return xy,np.zeros(len(xy))
    s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
    q=np.r_[np.arange(0,s[-1],spacing),s[-1]]
    return np.column_stack([np.interp(q,s,xy[:,a]) for a in (0,1)]),q

def curvature(xy,s,window=.20):
    if len(xy)<3 or s[-1]<2*window:return np.zeros(len(xy))
    c=np.clip(s,window,s[-1]-window)
    def at(q):return np.column_stack([np.interp(q,s,xy[:,a]) for a in (0,1)])
    a=at(c)-at(c-window);b=at(c+window)-at(c)
    return 2*np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])/np.maximum(1e-9,
      np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1))

def drivable(guard,xy):
    path,s=resample(xy)
    if len(path)<3 or s[-1]<.5:return None
    forward=guard.rotation[:,0]
    offsets=np.array([-.29,-.15,0.,.15,.30,.4351])
    initial=guard.distances(guard.base+offsets[:,None]*forward).min()
    if initial<=.001:return None
    start_margin=min(.14,max(.001,initial-.005))
    for join in (.7,1.,1.4,1.8,2.3,2.8,3.5):
        idx=min(int(np.searchsorted(s,join)),len(path)-1)
        end=path[idx]
        tangent=path[min(idx+1,len(path)-1)]-path[max(0,idx-1)]
        tangent/=max(1e-9,np.linalg.norm(tangent))
        distance=np.linalg.norm(end-guard.base)
        if (end-guard.base)@forward<.25:continue
        for handle in (.33,.5):
            controls=np.array([guard.base,guard.base+forward*distance*handle,
                               end-tangent*distance*handle,end])
            t=np.linspace(0,1,max(12,int(distance/.04)))[:,None]
            curve=(1-t)**3*controls[0]+3*(1-t)**2*t*controls[1]+3*(1-t)*t*t*controls[2]+t**3*controls[3]
            candidate,arc=resample(np.vstack([curve,path[idx+1:]]),.06)
            if np.max(curvature(candidate,arc))>1.20:continue
            delta=np.gradient(candidate,axis=0)
            directions=delta/np.maximum(np.linalg.norm(delta,axis=1,keepdims=True),1e-9)
            directions[0]=forward
            body=candidate[:,None,:]+directions[:,None,:]*offsets[None,:,None]
            clear=guard.distances(body.reshape(-1,2)).reshape(len(candidate),-1).min(1)
            required=start_margin+(.14-start_margin)*np.clip(arc/.8,0,1)
            if np.any(clear<required):continue
            return candidate
    return None
