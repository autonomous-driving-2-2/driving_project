"""Runtime validation of MPPI output and map-constrained fallback routing."""
import heapq
import math
import time
import numpy as np
from scipy.spatial import cKDTree
from tracking_speed import TrackingSpeed
from kinematic_path import drivable
from forward_lattice import route as forward_route


class PathGuard:
    def __init__(self, world, speed_settings=None):
        self.world = world
        self.map = world.map
        self.grid = self.map.dt.numpy()
        self.margin = 0.20
        self.last_mode = 'startup'
        self.cached = None
        self.cached_until = 0.0
        self.reason='none'
        self.failure_saved=False
        self.speed_policy=TrackingSpeed(speed_settings)
        self.current_speed=0.0

    def to_map(self, xy):
        return np.asarray(xy) @ self.rotation.T + self.origin

    def to_local(self, xy):
        return (np.asarray(xy)-self.origin) @ self.rotation

    def distances(self, xy):
        ij = np.floor((xy-[self.map.ox,self.map.oy])/self.map.res).astype(int)
        inside=(ij[:,0]>=0)&(ij[:,0]<self.map.w)&(ij[:,1]>=0)&(ij[:,1]<self.map.h)
        values=np.zeros(len(xy))
        values[inside]=self.grid[ij[inside,1],ij[inside,0]]-math.sqrt(2)*self.map.res
        if self.obstacle_tree is not None:
            values=np.minimum(values,self.obstacle_tree.query(xy)[0])
        return values

    def dense(self, xy):
        points=[]
        for a,b in zip(xy[:-1],xy[1:]):
            n=max(1,int(np.ceil(np.linalg.norm(b-a)/0.035)))
            points.extend(a+np.arange(n)[:,None]/n*(b-a))
        points.append(xy[-1])
        return np.asarray(points)

    def valid(self, xy, margin=None):
        if len(xy)<2 or not np.isfinite(xy).all():return False
        dense=self.dense(xy)
        if margin is None:
            away=np.linalg.norm(dense-self.base,axis=1)
            required=self.start_margin+(self.margin-self.start_margin)*np.clip(away/.6,0,1)
        else:required=margin
        return bool(np.all(self.distances(dense)>=required))

    def prepare(self, obs):
        self.current_speed=max(0.,float(obs['v0']))
        x,y,yaw=obs['lidar_pose'];c,s=np.cos(yaw),np.sin(yaw)
        self.rotation=np.array([[c,-s],[s,c]])
        self.origin=np.array([x,y])
        self.base=self.to_map([[-self.world.offset,0.]])[0]
        # Full raw beams include thin obstacles missed by model downsampling.
        scan=np.asarray(obs['raw_scan']);angles=np.asarray(obs['raw_angles'])
        good=np.isfinite(scan)&(scan>0.02)&(scan<8.)
        points=np.stack([scan[good]*np.cos(angles[good]),scan[good]*np.sin(angles[good])],-1)
        self.obstacle_tree=cKDTree(self.to_map(points)) if len(points) else None
        self.start_margin=max(.14,min(self.margin,float(self.distances(self.base[None])[0])-.02))

    def output_profile(self, xy):
        path,v,_=self.speed_policy.profile(xy,self.current_speed)
        return self.to_local(path[1:]),v[1:]

    def route(self, obs):
        # A coarse grid searches topology; every returned segment is checked at
        # fine resolution against the original map and the current full scan.
        stride=2;res=self.map.res*stride
        h=self.map.h//stride;w=self.map.w//stride
        coarse=self.grid[:h*stride,:w*stride].reshape(h,stride,w,stride).min((1,3))
        origin=np.array([self.map.ox,self.map.oy])
        yy,xx=np.mgrid[:h,:w]
        away=np.hypot(origin[0]+(xx+.5)*res-self.base[0],origin[1]+(yy+.5)*res-self.base[1])
        margins=self.start_margin+(self.margin-self.start_margin)*np.clip(away/.6,0,1)
        free=coarse>=margins+math.sqrt(2)*self.map.res
        def cell(p):return tuple(np.floor((p-origin)/res).astype(int))
        def point(p):return origin+(np.asarray(p)+.5)*res
        if self.obstacle_tree is not None:
            padding=res/math.sqrt(2)
            radius=int(math.ceil((self.margin+padding)/res))
            offsets=np.array([(dx,dy) for dy in range(-radius,radius+1) for dx in range(-radius,radius+1)])
            pts=self.obstacle_tree.data
            cells=np.floor((pts-origin)/res).astype(int)[:,None,:]+offsets[None,:,:]
            cx=np.clip(cells[:,:,0],0,w-1);cy=np.clip(cells[:,:,1],0,h-1)
            near=np.linalg.norm(origin+(cells+.5)*res-pts[:,None,:],axis=-1)<margins[cy,cx]+padding
            indices=cells[near]
            good=(indices[:,0]>=0)&(indices[:,0]<w)&(indices[:,1]>=0)&(indices[:,1]<h)
            indices=indices[good];free[indices[:,1],indices[:,0]]=False
        start=cell(self.base)
        if 0<=start[0]<w and 0<=start[1]<h and self.distances(self.base[None])[0]>=self.start_margin:
            free[start[1],start[0]]=True
        if not(0<=start[0]<w and 0<=start[1]<h) or not free[start[1],start[0]]:
            self.reason=f'start_blocked_clearance_{self.distances(self.base[None])[0]:.3f}'
            return None
        reference=self.to_map(obs['rl'][:,:2])
        goals=[]
        for i in range(min(len(reference)-1,12),3,-1):
            g=cell(reference[i])
            if 0<=g[0]<w and 0<=g[1]<h and free[g[1],g[0]]:goals.append(g)
        if not goals:self.reason='no_goal';return None
        goal=goals[0]
        # Bound the search around the local reference, not the entire circuit.
        corridor=np.vstack([self.base,reference])
        lo=np.maximum(np.floor((corridor.min(0)-2-origin)/res).astype(int),0)
        hi=np.minimum(np.ceil((corridor.max(0)+2-origin)/res).astype(int),[w-1,h-1])
        queue=[(math.dist(start,goal),0.,start)];cost={start:0.};parent={}
        found=False
        for _ in range(40000):
            if not queue:break
            _,g,u=heapq.heappop(queue)
            if g>cost[u]+1e-9:continue
            if u==goal:found=True;break
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
                v=(u[0]+dx,u[1]+dy);x,y=v
                if not(lo[0]<=x<=hi[0] and lo[1]<=y<=hi[1]) or not free[y,x]:continue
                if dx and dy and (not free[u[1],x] or not free[y,u[0]]):continue
                step=math.hypot(dx,dy)*(1.+0.8/max(float(coarse[y,x]),.05))
                ng=g+step
                if ng<cost.get(v,float('inf')):
                    cost[v]=ng;parent[v]=u
                    heapq.heappush(queue,(ng+math.dist(v,goal),ng,v))
        if not found:self.reason=f'search_failed_nodes_{len(cost)}';return None
        route=[goal]
        while route[-1]!=start:route.append(parent[route[-1]])
        xy=np.array([point(p) for p in route[::-1]]);xy[0]=self.base
        # Remove staircase corners only when the replacement is collision-free.
        simplified=[xy[0]];i=0
        while i<len(xy)-1:
            j=len(xy)-1
            while j>i+1 and not self.valid(np.array([xy[i],xy[j]]),self.margin+.1):j-=1
            simplified.append(xy[j]);i=j
        xy=np.array(simplified)
        for _ in range(3):
            smooth=np.vstack([xy[0],np.stack([.75*xy[:-1]+.25*xy[1:],.25*xy[:-1]+.75*xy[1:]],1).reshape(-1,2),xy[-1]])
            if self.valid(smooth):xy=smooth
        lengths=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(xy,axis=0),axis=1))]
        if lengths[-1]>0.15:
            positions=np.r_[np.arange(0.,lengths[-1],.15),lengths[-1]]
            sampled=np.stack([np.interp(positions,lengths,xy[:,axis]) for axis in (0,1)],axis=-1)
            if self.valid(sampled):xy=sampled
        if not self.valid(xy):self.reason='final_route_invalid';return None
        return xy

    def select(self, xy, speeds, samples, weights, obs):
        self.prepare(obs)
        if self.cached is not None and time.monotonic()<self.cached_until:
            i=int(np.argmin(np.linalg.norm(self.cached-self.base,axis=1)))
            candidate=np.vstack([self.base,self.cached[i+1:]])
            candidate=drivable(self,candidate) if len(candidate)>2 else None
            if candidate is not None:
                self.last_mode='cached_map_route'
                return self.output_profile(candidate)
        candidate=np.vstack([self.base,self.to_map(xy)])
        candidate=drivable(self,candidate)
        if candidate is not None:
            self.cached=candidate;self.cached_until=time.monotonic()+.5
            self.last_mode='validated_mean'
            return self.output_profile(candidate)
        if samples is not None:
            from mppi_sampling import polar_to_xy
            for i in np.argsort(-weights.numpy())[:8]:
                trial=polar_to_xy(samples[i,:,0],self.world_radii).numpy()
                candidate=np.vstack([self.base,self.to_map(trial)])
                candidate=drivable(self,candidate)
                if candidate is not None:
                    self.cached=candidate;self.cached_until=time.monotonic()+.5
                    self.last_mode='validated_sample'
                    return self.output_profile(candidate)
        guide=self.route(obs)
        if guide is None: guide=np.vstack([self.base,self.to_map(obs['rl'][2:,:2])])
        candidate=drivable(self,guide)
        if candidate is None: candidate=forward_route(self,guide)
        if candidate is None: self.reason='no_forward_feasible_route'
        if candidate is not None:
            self.cached=candidate;self.cached_until=time.monotonic()+.5
            self.last_mode='map_route'
            return self.output_profile(candidate)
        self.last_mode='no_safe_path/'+self.reason
        if not self.failure_saved:
            np.savez('/tmp/path_guard_failure.npz',**obs)
            self.failure_saved=True
        # Explicit hold request, never a wall-crossing route with positive speed.
        return np.array([[-self.world.offset,0.],[-self.world.offset+.01,0.],[-self.world.offset+.02,0.]]),np.zeros(3)
