"""Low-discrepancy Gaussian bases, preserving the team's cumsum transform.

양진우. Inspired by Halton-MPPI (2026), not a reproduction of its OU controller:
https://doi.org/10.3390/drones10020096
"""
import math
import numpy as np
import torch
from scipy.special import ndtri
from scipy.stats import qmc


# QuasiSampler 클래스는 양진우 담당
class QuasiSampler:
    def __init__(self,radii,config):
        self.n=len(radii);self.config=dict(config);self.base=config.get('base','smooth')
        self.scheme=config.get('scheme','sobol');self.reuse=bool(config.get('reuse',False));self.tables={}
        if self.base not in ('iid','smooth','smooth_vshift'):raise ValueError('unsupported base covariance')
        if self.scheme not in ('sobol','halton','random'):raise ValueError('unknown sampling scheme')

    def prepare(self,device=None,dtype=None):
        # No random draw is consumed before the actual sampling call.
        return self

    # sample 함수는 양진우 담당
    def sample(self,shape,generator=None,device=None,dtype=None):
        if len(shape)!=4 or shape[-2:]!=(self.n,2):raise ValueError('expected (B,K,n_rings,2)')
        if self.scheme=='random':
            z=torch.randn(shape,generator=generator,device=device,dtype=dtype)
            if self.base in ('smooth','smooth_vshift'):z=z.cumsum(dim=-2)/math.sqrt(self.n)
            if self.base=='smooth_vshift':
                shift=torch.randn((*shape[:-2],1),generator=generator,device=device,dtype=dtype)
                z=torch.stack([z[...,0],(shift+z[...,1])*math.sqrt(.5)],dim=-1)
            return z
        target_dtype=dtype or torch.float32
        count=shape[0]*shape[1];dimension=2*self.n+(self.base=='smooth_vshift')
        seed=int(self.config.get('seed',0)) if self.reuse else int(torch.randint(0,2**30,(1,),generator=generator,device=device).item())
        key=(shape,seed,str(device),target_dtype)
        if self.reuse and key in self.tables:return self.tables[key].clone()
        if self.scheme=='sobol':
            u=torch.quasirandom.SobolEngine(dimension,scramble=True,seed=seed).draw(count,dtype=torch.float64)
            gaussian=(math.sqrt(2.)*torch.erfinv((2*u-1).clamp(-1+1e-12,1-1e-12))).to(device=device,dtype=target_dtype)
        else:
            u=qmc.Halton(dimension,scramble=True,seed=seed).random(count)
            gaussian=torch.as_tensor(ndtri(np.clip(u,1e-12,1-1e-12)),device=device,dtype=target_dtype)
        z=gaussian[:,:2*self.n].reshape(shape)
        if self.base in ('smooth','smooth_vshift'):z=z.cumsum(dim=-2)/math.sqrt(self.n)
        if self.base=='smooth_vshift':
            shift=gaussian[:,-1].reshape(shape[0],shape[1],1)
            z=torch.stack([z[...,0],(shift+z[...,1])*math.sqrt(.5)],dim=-1)
        if self.reuse:self.tables[key]=z.detach().clone()
        return z
