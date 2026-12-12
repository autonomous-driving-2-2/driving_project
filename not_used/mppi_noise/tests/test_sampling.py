"""Distribution and spatial-coordinate checks; no race-performance claims."""
import unittest
import numpy as np
import torch
from mppi_noise.sampling import SpatialSampler
from mppi_noise.quasi import QuasiSampler


class SamplingTests(unittest.TestCase):
    def setUp(self):self.radii=.4*1.3**np.arange(10)

    def test_preserves_near_far_marginal_variances(self):
        for method in ('spatial_lp','spatial_laguerre'):
            sampler=SpatialSampler(self.radii,{'method':method})
            samples=sampler.sample((1,30000,10,2),torch.Generator().manual_seed(10),dtype=torch.float64)
            expected=torch.arange(1,11,dtype=torch.float64)/10
            actual=samples.var(dim=1,unbiased=False)[0]
            self.assertTrue(torch.allclose(actual,expected[:,None].expand_as(actual),rtol=.035,atol=.003))
            self.assertLess(float(samples.mean(dim=1).abs().max()),.025)

    def test_preserves_vshift_common_speed_component(self):
        sampler=SpatialSampler(self.radii,{'method':'spatial_lp','base':'smooth_vshift'})
        samples=sampler.sample((1,30000,10,2),torch.Generator().manual_seed(11),dtype=torch.float64)
        expected=.5+.5*torch.arange(1,11,dtype=torch.float64)/10
        self.assertTrue(torch.allclose(samples[...,1].var(dim=1,unbiased=False)[0],expected,rtol=.035,atol=.003))

    def test_laguerre_has_configured_rank(self):
        sampler=SpatialSampler(self.radii,{'method':'spatial_laguerre','basis':3})
        samples=sampler.sample((1,100,10,2),torch.Generator().manual_seed(0),dtype=torch.float64)
        self.assertEqual(int(torch.linalg.matrix_rank(samples[0,:,:,0],tol=1e-9)),3)

    def test_uses_distance_not_just_ring_index(self):
        a=SpatialSampler(self.radii,{'method':'spatial_lp'})
        b=SpatialSampler(self.radii*2,{'method':'spatial_lp'})
        self.assertFalse(np.allclose(a.theta@a.theta.T,b.theta@b.theta.T))
        self.assertTrue(np.allclose(np.sum(a.theta*a.theta,axis=1),np.sum(b.theta*b.theta,axis=1)))

    def test_rejects_invalid_geometry_and_bandwidth(self):
        for radii,config in [(self.radii[::-1],{'method':'spatial_lp'}),
                             (self.radii,{'method':'spatial_lp','cutoff':-1}),
                             (self.radii,{'method':'spatial_laguerre','basis':11})]:
            with self.assertRaises(ValueError):SpatialSampler(radii,config)

    def test_seed_reproducibility(self):
        sampler=SpatialSampler(self.radii,{'method':'spatial_lp'})
        a=sampler.sample((1,10,10,2),torch.Generator().manual_seed(12))
        b=sampler.sample((1,10,10,2),torch.Generator().manual_seed(12))
        self.assertTrue(torch.equal(a,b))

    def test_qmc_preserves_smooth_covariance_in_a_large_sample(self):
        sampler=QuasiSampler(self.radii,{'scheme':'sobol','base':'smooth'})
        samples=sampler.sample((1,16384,10,2),torch.Generator().manual_seed(5),dtype=torch.float64)
        covariance=torch.cov(samples[0,:,:,0].T).numpy()
        expected=np.minimum.outer(np.arange(1,11),np.arange(1,11))/10
        self.assertTrue(np.allclose(covariance,expected,atol=.006))

    def test_reused_qmc_bank_is_stable_between_plans(self):
        sampler=QuasiSampler(self.radii,{'scheme':'sobol','reuse':True,'seed':3})
        a=sampler.sample((1,256,10,2),torch.Generator().manual_seed(1))
        b=sampler.sample((1,256,10,2),torch.Generator().manual_seed(2))
        self.assertTrue(torch.equal(a,b))


if __name__=='__main__':unittest.main()
