"""Variance-matched spatial perturbations for the team's polar-ring planner.

Author: 양진우. These are spatial adaptations, not reproductions of the papers'
time-domain controllers or their theoretical guarantees.
LP source: https://arxiv.org/abs/2503.11717
Laguerre source: https://arxiv.org/abs/2611.24106
"""
from functools import lru_cache

import numpy as np
import torch
from scipy.signal import butter, sosfilt
from scipy.special import eval_laguerre


# _factor 함수는 양진우 담당
def _factor(radii, method, cutoff, order, basis, length, grid_step):
    r=np.asarray(radii,dtype=np.float64)
    if r.ndim!=1 or len(r)<2 or not np.isfinite(r).all() or r[0]<=0 or np.any(np.diff(r)<=0):
        raise ValueError('radii must be finite, positive and strictly increasing')
    n=len(r)
    if method=='spatial_lp':
        if not np.isfinite([cutoff,grid_step]).all() or grid_step<=0 or not 0<cutoff<.5/grid_step:
            raise ValueError('cutoff must be positive and below the spatial grid Nyquist frequency')
        if order not in (1,2,3,4):raise ValueError('supported Butterworth orders are 1 through 4')
        size=max(512,int(12/(cutoff*grid_step)))
        if size>20000:raise ValueError('cutoff/grid_step requires an excessively long impulse response')
        impulse=np.zeros(size);impulse[0]=1.
        response=sosfilt(butter(order,cutoff,fs=1/grid_step,output='sos'),impulse)
        covariance=np.correlate(response,response,mode='full')[len(response)-1:]
        covariance/=covariance[0]
        corr=np.interp(np.abs(r[:,None]-r[None,:]),np.arange(len(covariance))*grid_step,covariance)
        transform=np.linalg.cholesky(corr+np.eye(n)*1e-10)
    elif method=='spatial_laguerre':
        if not 1<=basis<=n or not np.isfinite(length) or length<=0:
            raise ValueError('basis must be 1..number of rings and length must be positive')
        coordinate=r/length
        transform=np.stack([np.exp(-coordinate/2)*eval_laguerre(j,coordinate) for j in range(basis)],axis=1)
    else:raise ValueError('unknown spatial noise method: '+str(method))
    norm=np.linalg.norm(transform,axis=1,keepdims=True)
    if not np.isfinite(norm).all() or np.any(norm<1e-12):raise ValueError('degenerate spatial basis')
    transform/=norm
    # Preserve Var(eps_i)=i/n from the original cumsum noise, not unit variance.
    return np.sqrt(np.arange(1,n+1)/n)[:,None]*transform


# SpatialSampler 클래스는 양진우 담당
class SpatialSampler:
    def __init__(self,radii,config):
        self.config=dict(config);self.method=self.config['method'];self.base=self.config.get('base','smooth')
        if self.base not in ('smooth','smooth_vshift'):raise ValueError('base must be smooth or smooth_vshift')
        self.radii=tuple(float(x) for x in radii);self.tensors={}
        c=self.config
        self.theta=_factor(self.radii,self.method,float(c.get('cutoff_theta',c.get('cutoff',.2))),
                           int(c.get('order',2)),int(c.get('basis',4)),float(c.get('length',1.5)),float(c.get('grid_step',.02)))
        self.speed=_factor(self.radii,self.method,float(c.get('cutoff_speed',c.get('cutoff',.2))),
                           int(c.get('order',2)),int(c.get('basis',4)),float(c.get('length',1.5)),float(c.get('grid_step',.02)))

    # prepare 함수는 양진우 담당
    def prepare(self,device=None,dtype=None):
        key=(str(device),dtype)
        if key not in self.tensors:
            self.tensors[key]=(torch.as_tensor(self.theta,device=device,dtype=dtype or torch.float32),
                               torch.as_tensor(self.speed,device=device,dtype=dtype or torch.float32))
        return self.tensors[key]

    # sample 함수는 양진우 담당
    def sample(self,shape,generator=None,device=None,dtype=None):
        if len(shape)!=4 or shape[-2:]!=(len(self.radii),2):raise ValueError('expected shape (B,K,n_rings,2)')
        theta,speed=self.prepare(device,dtype)
        latent=torch.randn((*shape[:-2],theta.shape[1],2),generator=generator,device=device,dtype=dtype)
        if np.array_equal(self.theta,self.speed):
            result=torch.einsum('np,bkpc->bknc',theta,latent)
        else:
            result=torch.stack([torch.einsum('np,bkp->bkn',theta,latent[...,0]),
                                torch.einsum('np,bkp->bkn',speed,latent[...,1])],dim=-1)
        if self.base=='smooth_vshift':
            shift=torch.randn((*shape[:-2],1),generator=generator,device=device,dtype=dtype)
            result=torch.stack([result[...,0],(shift+result[...,1])*.5**.5],dim=-1)
        return result


# _cached 함수는 양진우 담당
@lru_cache(maxsize=32)
def _cached(radii,items):
    config=dict(items)
    if config.get('method') in ('qmc','legacy'):
        from .quasi import QuasiSampler
        if config.get('method')=='legacy':config={**config,'scheme':'random'}
        return QuasiSampler(radii,config)
    return SpatialSampler(radii,config)


# prepare_noise 함수는 양진우 담당
def prepare_noise(config,radii,device=None,dtype=None):
    if not isinstance(config,dict):raise TypeError('structured noise configuration must be a mapping')
    if radii is None:raise ValueError('actual checkpoint ring radii are required')
    if isinstance(radii,torch.Tensor):radii=radii.detach().cpu().tolist()
    sampler=_cached(tuple(float(x) for x in radii),tuple(sorted(config.items())))
    sampler.prepare(device,dtype)
    return sampler


# sample_structured_noise 함수는 양진우 담당
def sample_structured_noise(shape,config,radii,generator=None,device=None,dtype=None):
    return prepare_noise(config,radii,device,dtype).sample(shape,generator,device,dtype)
