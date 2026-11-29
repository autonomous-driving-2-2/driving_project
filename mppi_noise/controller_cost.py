"""Evaluate curvature in the same geometry used by the ROS C++ PP input.

양진우. This changes the curvature model, not the checkpoint's cost weights or
the controller's speed setting. It is an engineering adaptation, not a paper's
claimed performance result.
"""
import torch


# controller_curvature 함수는 양진우 담당
def controller_curvature(samples,radii,offset=.27):
    theta=samples[...,0]
    points=torch.stack([radii*torch.cos(theta)+offset,radii*torch.sin(theta)],-1)
    origin=points.new_zeros(*points.shape[:-2],1,2)
    points=torch.cat([origin,points],-2)
    segment=points.diff(dim=-2)
    length=segment.norm(dim=-1).clamp_min(1e-9)
    a,b=segment[...,:-1,:],segment[...,1:,:]
    cross=a[...,0]*b[...,1]-a[...,1]*b[...,0]
    middle=2*cross/(length[...,:-1]*length[...,1:]*(a+b).norm(dim=-1).clamp_min(1e-9))
    # ROS rows: [middle[0], *middle, middle[-1]], omit base-origin row.
    return torch.cat([middle,middle[...,-1:]],-1)


# ControllerMatchedCost 클래스는 양진우 담당
class ControllerMatchedCost:
    def __init__(self,original,offset=.27):
        self.original=original;self.radii=original.radii;self.offset=offset
        self.kappa_max=original.kappa_max

    def __call__(self,samples,ctx):
        base=self.original
        features=base.feature_values(samples,ctx)
        curvature=controller_curvature(samples,self.radii,self.offset).abs()
        features['curvature']=torch.relu(curvature-base.kappa_max).pow(base.dyn_power).sum(-1)
        lat=torch.relu(samples[...,1]**2*curvature-base.a_lat_max).pow(base.dyn_power)
        if base.lat_accel_gamma!=1:
            lat=lat*base.lat_accel_gamma**torch.arange(lat.shape[-1],device=lat.device,dtype=lat.dtype)
        features['lat_accel']=lat.sum(-1)
        phi=torch.stack([features[name] for name in base.features],-1)/base.scales
        value=(phi*base.weights()).sum(-1)
        if base.bubble_radius>0:
            pen=features['bubble']
            value=value+torch.where(pen>0,base.block_cost*(1+pen/.01),torch.zeros_like(pen))
        return value
