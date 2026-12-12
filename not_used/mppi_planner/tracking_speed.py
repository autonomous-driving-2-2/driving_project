"""Curvature speed envelope with braking preview and acceleration limits."""
import numpy as np

DEFAULTS=dict(max_speed=3.0,max_lat_acc=3.0,braking=2.0,acceleration=2.0,
              reaction_time=0.20,braking_margin=0.15,curvature_window=0.35,spacing=0.20)

class TrackingSpeed:
    def __init__(self, settings=None):
        self.p={**DEFAULTS,**(settings or {})}
        if any(not np.isfinite(v) or v<=0 for v in self.p.values()):
            raise ValueError('Tracking speed settings must be finite and positive')

    def resample(self, xy):
        xy=np.asarray(xy,dtype=float)
        keep=np.r_[True,np.linalg.norm(np.diff(xy,axis=0),axis=1)>1e-6]
        xy=xy[keep]
        if len(xy)<2:return xy,np.zeros(len(xy))
        s=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        # Retain every original vertex: resampling cannot cut a checked corner.
        q=np.unique(np.r_[s,np.arange(0,s[-1],self.p['spacing'])])
        q=q[np.r_[True,np.diff(q)>1e-6]]
        path=np.stack([np.interp(q,s,xy[:,a]) for a in (0,1)],axis=-1)
        return path,q

    def profile(self, xy, current_speed=0.0):
        path,s=self.resample(xy)
        if len(path)<3 or s[-1]<0.05:return path,np.zeros(len(path)),np.zeros(len(path))
        window=min(self.p['curvature_window'],s[-1]/3.)
        centers=np.clip(s,window,s[-1]-window)
        def interp(q):return np.stack([np.interp(q,s,path[:,a]) for a in (0,1)],axis=-1)
        a=interp(centers)-interp(centers-window)
        b=interp(centers+window)-interp(centers)
        den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)*np.linalg.norm(a+b,axis=1)
        k=2*np.abs(a[:,0]*b[:,1]-a[:,1]*b[:,0])/np.maximum(den,1e-9)
        limit=np.minimum(self.p['max_speed'],np.sqrt(self.p['max_lat_acc']/np.maximum(k,1e-5)))
        limit[-1]=0.0
        v=limit.copy();brake=self.p['braking'];delay=self.p['reaction_time']
        for i in range(len(v)-1):
            slower=limit[i+1:]<limit[i]-1e-6
            if slower.any():
                distance=np.maximum(0.,s[i+1:][slower]-s[i]-self.p['braking_margin'])
                # d >= v*tau + (v^2-v_target^2)/(2*b).
                allowed=-brake*delay+np.sqrt((brake*delay)**2+limit[i+1:][slower]**2+2*brake*distance)
                v[i]=min(v[i],float(allowed.min()))
        for i in range(len(v)-2,-1,-1):
            v[i]=min(v[i],np.sqrt(v[i+1]**2+2*brake*(s[i+1]-s[i])))
        v[0]=min(v[0],max(0.,float(current_speed)))
        for i in range(1,len(v)):
            v[i]=min(v[i],np.sqrt(v[i-1]**2+2*self.p['acceleration']*(s[i]-s[i-1])))
        return path,v,k
