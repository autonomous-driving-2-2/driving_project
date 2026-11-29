import importlib.util
import sys
import unittest
from pathlib import Path
import numpy as np
import torch
from mppi_noise.controller_cost import controller_curvature,ControllerMatchedCost
from mppi_noise.projection import project_candidates

ROOT=Path(__file__).resolve().parents[2]


def load_module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);module=importlib.util.module_from_spec(spec)
    sys.modules[name]=module;spec.loader.exec_module(module);return module


class ControllerGeometryTests(unittest.TestCase):
    def test_curvature_matches_actual_ros_waypoint_conversion(self):
        port=load_module('test_team_pp_geometry',ROOT/'mppi_base_planner/cpp_pure_pursuit.py')
        radii=torch.tensor(.4*1.3**np.arange(10),dtype=torch.float64)
        sample=torch.randn((1,1,10,2),generator=torch.Generator().manual_seed(14),dtype=torch.float64)*.04
        sample[...,1]=4.
        theta=sample[0,0,:,0].numpy();r=radii.numpy();xy=np.c_[r*np.cos(theta),r*np.sin(theta)]
        actual=port.local_waypoints(xy,np.full(10,4.),[2.,-3.,.4],.27)
        predicted=controller_curvature(sample,radii)[0,0].numpy()
        self.assertTrue(np.allclose(predicted,actual[1:,5],atol=1e-9))

    def test_projection_preserves_speed_and_straight_line(self):
        r=torch.tensor(.4*1.3**np.arange(10),dtype=torch.float64)
        sample=torch.zeros((1,4,10,2),dtype=torch.float64);sample[...,1]=4.
        out=project_candidates(sample,r,{'projection':'curvature'})
        self.assertTrue(torch.equal(out[...,1],sample[...,1]))
        self.assertLess(float(out[...,0].abs().max()),1e-9)

    def test_geometry_scales_in_physical_distance(self):
        r=torch.tensor(.4*1.3**np.arange(10),dtype=torch.float64)
        sample=torch.randn((1,4,10,2),generator=torch.Generator().manual_seed(15),dtype=torch.float64)*.05
        a=project_candidates(sample,r,{'projection':'curvature'},1.16)
        b=project_candidates(sample,r*2,{'projection':'curvature','lidar_offset':.54,'projection_step':.08},.58)
        self.assertTrue(torch.allclose(a,b,atol=1e-9))

    def test_mean_anchor_keeps_rng_state_and_includes_policy_mean(self):
        sampling=load_module('test_main_sampler',ROOT/'mppi_planner/mppi_sampling.py')
        r=torch.tensor(.4*1.3**np.arange(10),dtype=torch.float64)
        class Cost:
            radii=r
            def __call__(self,values,ctx):return values.square().sum((-1,-2))
        mean=torch.zeros((1,10,2),dtype=torch.float64);mean[...,1]=4.
        var=torch.ones_like(mean)*.1;a=torch.Generator().manual_seed(4);b=torch.Generator().manual_seed(4)
        _,samples,_,_=sampling.sample_and_average(mean,var,64,{},Cost(),generator=a,noise={'method':'legacy','base':'smooth','include_mean':True})
        sampling.sample_and_average(mean,var,64,{},Cost(),generator=b,noise='smooth')
        self.assertTrue(torch.equal(samples[:,0],mean))
        self.assertTrue(torch.equal(a.get_state(),b.get_state()))


if __name__=='__main__':unittest.main()
