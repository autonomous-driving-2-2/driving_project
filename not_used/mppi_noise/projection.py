"""Curvature-consistent spatial candidate projection, inspired by pi-MPPI.

양진우. A bounded-curvature planar path adaptation, not the paper's fixed-wing
optimizer or a proof about the final PP command's derivatives.
https://arxiv.org/abs/2504.10962
"""
import math
from functools import lru_cache
import numpy as np
import torch


# _geometry 함수는 양진우 담당
@lru_cache(maxsize=16)
def _geometry(radii,offset,heading_limit,step):
    r=np.asarray(radii,float);s=r+offset;length=float(s[-1])
    design=np.stack([s**2/(2*r),s**3/(6*r*length),s**4/(12*r*length**2)],axis=1)
    inverse=np.linalg.pinv(design,rcond=1e-5)
    distance=1.02*(float(r[-1])+offset)/math.cos(heading_limit)
    n=int(math.ceil(distance/step));ds=distance/n
    grid=(np.arange(n)+.5)*ds
    basis=np.stack([np.ones(n),grid/length,(grid/length)**2])
    return inverse,basis,ds


# project_candidates 함수는 양진우 담당
def project_candidates(samples,radii,config,kappa_max=1.16):
    if config.get('projection')!='curvature':return samples
    offset=float(config.get('lidar_offset',.27));heading_limit=float(config.get('projection_heading_limit',1.))
    step=float(config.get('projection_step',.04))
    if not 0<heading_limit<1.4 or not 0<step<=.1 or kappa_max<=0:raise ValueError('invalid projection geometry')
    r=tuple(float(x) for x in radii.detach().cpu().tolist())
    inverse,basis,ds=_geometry(r,offset,heading_limit,step)
    inverse=samples.new_tensor(inverse);basis=samples.new_tensor(basis)
    coefficients=samples[...,0]@inverse.T
    kappa=(coefficients@basis).clamp(-kappa_max,kappa_max)
    heading=(kappa.cumsum(-1)*ds).clamp(-heading_limit,heading_limit)
    x=torch.cat([heading.new_zeros(*heading.shape[:-1],1),torch.cos(heading).cumsum(-1)*ds],-1)-offset
    y=torch.cat([heading.new_zeros(*heading.shape[:-1],1),torch.sin(heading).cumsum(-1)*ds],-1)
    distance=torch.sqrt(x*x+y*y)
    ring=samples.new_tensor(r)
    crossed=distance[...,None]>=ring
    first=crossed.to(torch.int32).argmax(-2).clamp(min=1)
    x0=x.gather(-1,first-1);y0=y.gather(-1,first-1)
    dx=x.gather(-1,first)-x0;dy=y.gather(-1,first)-y0
    a=(dx*dx+dy*dy).clamp_min(1e-12);b=2*(x0*dx+y0*dy);c=x0*x0+y0*y0-ring*ring
    fraction=((-b+torch.sqrt((b*b-4*a*c).clamp_min(0)))/(2*a)).clamp(0,1)
    theta=torch.atan2(y0+fraction*dy,x0+fraction*dx)
    projected=torch.stack([theta,samples[...,1]],-1)
    return torch.where(crossed.any(-2)[...,None],projected,samples)
