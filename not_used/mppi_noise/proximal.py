"""Spatial nominal carryover + soft NN prior, inspired by ProxPI (2026).

양진우. Reprojects the previous selected path onto the actual polar rings.
It does not shift ring indices as if they were time steps. The paper's linear
analysis and robot experiments do not establish guarantees for this adaptation.
https://arxiv.org/abs/2609.00941
"""
import math
import numpy as np
import torch


# circle_resample 함수는 양진우 담당
def circle_resample(points,speeds,radii,fallback):
    """First forward segment/circle intersection in path order; extend the tail."""
    points=np.asarray(points,dtype=float);speeds=np.asarray(speeds,dtype=float)
    keep=np.r_[True,np.linalg.norm(np.diff(points,axis=0),axis=1)>1e-7]
    points=points[keep];speeds=speeds[keep]
    result=np.array(fallback,dtype=float,copy=True)
    if len(points)<2:return result
    direction=points[-1]-points[-2];direction/=max(np.linalg.norm(direction),1e-9)
    points=np.vstack([points,points[-1]+direction*2*float(radii[-1])]);speeds=np.r_[speeds,speeds[-1]]
    for i,radius in enumerate(radii):
        found=False
        for a,b,va,vb in zip(points[:-1],points[1:],speeds[:-1],speeds[1:]):
            ab=b-a;aa=float(ab@ab);bb=float(2*a@ab);cc=float(a@a-radius**2)
            discriminant=bb*bb-4*aa*cc
            if aa<1e-12 or discriminant<0:continue
            for t in sorted(((-bb-math.sqrt(discriminant))/(2*aa),(-bb+math.sqrt(discriminant))/(2*aa))):
                if not 0<=t<=1:continue
                point=a+t*ab
                if point[0]<=0:continue
                result[i]=[math.atan2(point[1],point[0]),np.clip(va+t*(vb-va),0.,10.)]
                found=True;break
            if found:break
    return result


# ProximalCost 클래스는 양진우 담당
class ProximalCost:
    def __init__(self,original,prior,weight):
        if not np.isfinite(weight) or weight<0:raise ValueError('prior weight must be finite and nonnegative')
        self.original=original;self.prior=prior;self.weight=weight;self.radii=original.radii
        self.kappa_max=getattr(original,'kappa_max',1.16)

    def __call__(self,samples,ctx):
        cost=self.original(samples,ctx)
        scale=samples.new_tensor([.1,1.])
        return cost+self.weight*((samples-self.prior[:,None])/scale).square().mean((-1,-2))


# SpatialNominal 클래스는 양진우 담당
class SpatialNominal:
    def __init__(self,radii,config):
        self.radii=radii.detach().cpu().numpy();self.config=dict(config)
        self.previous_points=None;self.previous_speeds=None;self.last_source=None

    def reset(self):
        self.previous_points=None;self.previous_speeds=None

    # center 함수는 양진우 담당
    def center(self,prior,obs,ctx):
        if 'sampling_pose' not in obs:raise ValueError('Spatial carryover requires the same estimated pose already used by MPPI')
        pose=np.asarray(obs['sampling_pose'],dtype=float);offset=float(obs.get('sampling_offset',.27))
        co,si=math.cos(pose[2]),math.sin(pose[2]);rotation=np.array([[co,si],[-si,co]])
        lidar=pose[:2]+offset*np.array([co,si])
        reference=ctx['raceline'][0].detach().cpu().numpy()
        points=reference[:,:2];speeds=reference[:,2];self.last_source='reference_initialization'
        if self.previous_points is not None and self.config.get('carry',True):
            points=(self.previous_points-lidar)@rotation.T;speeds=self.previous_speeds;self.last_source='reprojected_previous'
        fallback=prior[0].detach().cpu().numpy()
        center=circle_resample(points,speeds,self.radii,fallback)
        # 초기 목표 속도는 기존 NN 값을 유지한다. 경로 형상만 레이스라인으로 초기화.
        if self.last_source=='reference_initialization' and self.config.get('initial_speed','policy')=='policy':
            center[:,1]=fallback[:,1]
        return torch.as_tensor(center,device=prior.device,dtype=prior.dtype)[None]

    # commit 함수는 양진우 담당
    def commit(self,path,obs):
        p=path[0].detach().cpu().numpy();pose=np.asarray(obs['sampling_pose'],dtype=float)
        offset=float(obs.get('sampling_offset',.27));co,si=math.cos(pose[2]),math.sin(pose[2])
        xy=np.c_[self.radii*np.cos(p[:,0]),self.radii*np.sin(p[:,0])]+[offset,0.]
        self.previous_points=np.vstack([pose[:2],xy@np.array([[co,si],[-si,co]])+pose[:2]])
        self.previous_speeds=np.r_[p[0,1],p[:,1]]
