import unittest
import numpy as np
import torch
from mppi_noise.proximal import SpatialNominal,circle_resample
from mppi_noise.quasi import QuasiSampler


class ProximalTests(unittest.TestCase):
    def test_initial_geometry_does_not_raise_the_nn_target_speed(self):
        radii=torch.tensor(.4*1.3**np.arange(10),dtype=torch.float64)
        nominal=SpatialNominal(radii,{})
        prior=torch.zeros((1,10,2),dtype=torch.float64);prior[...,1]=2.
        ctx={'raceline':torch.tensor([[[0.,0.,10.],[7.,0.,10.]]],dtype=torch.float64)}
        center=nominal.center(prior,{'sampling_pose':np.zeros(3),'sampling_offset':.27},ctx)
        self.assertTrue(torch.equal(center[...,1],prior[...,1]))

    def test_reference_circle_has_correct_polar_geometry(self):
        r=.4*1.3**np.arange(10);curvature=.3;s=np.linspace(0,8,1001)
        points=np.c_[np.sin(curvature*s)/curvature,(1-np.cos(curvature*s))/curvature]
        path=circle_resample(points,np.full(len(s),4.),r,np.zeros((10,2)))
        self.assertTrue(np.allclose(path[:,0],np.arcsin(curvature*r/2),atol=2e-5))
        self.assertTrue(np.allclose(path[:,1],4.))

    def test_previous_path_is_reprojected_after_translation_and_rotation(self):
        radii=torch.tensor(.4*1.3**np.arange(10),dtype=torch.float64)
        nominal=SpatialNominal(radii,{})
        previous=torch.zeros((1,10,2),dtype=torch.float64);previous[...,1]=4.
        nominal.commit(previous,{'sampling_pose':np.array([0.,0.,0.]),'sampling_offset':.27})
        pose=np.array([.2,0.,.2]);obs={'sampling_pose':pose,'sampling_offset':.27}
        ctx={'raceline':torch.tensor([[[0.,0.,4.],[7.,0.,4.]]],dtype=torch.float64)}
        result=nominal.center(previous,obs,ctx)[0].numpy()
        xy=np.c_[radii.numpy()*np.cos(result[:,0]),radii.numpy()*np.sin(result[:,0])]+[.27,0.]
        co,si=np.cos(pose[2]),np.sin(pose[2]);world=xy@np.array([[co,si],[-si,co]])+pose[:2]
        self.assertTrue(np.allclose(world[:,1],0.,atol=1e-7))
        self.assertEqual(nominal.last_source,'reprojected_previous')

    def test_legacy_sampler_preserves_rng_consumption(self):
        shape=(1,16,10,2)
        for base in ('iid','smooth','smooth_vshift'):
            a=torch.Generator().manual_seed(9);b=torch.Generator().manual_seed(9)
            sampler=QuasiSampler(range(1,11),{'scheme':'random','base':base})
            actual=sampler.sample(shape,a)
            expected=torch.randn(shape,generator=b)
            if base in ('smooth','smooth_vshift'):expected=expected.cumsum(-2)/10**.5
            if base=='smooth_vshift':
                shift=torch.randn((1,16,1),generator=b)
                expected=torch.stack([expected[...,0],(shift+expected[...,1])*.5**.5],-1)
            self.assertTrue(torch.equal(actual,expected))
            self.assertTrue(torch.equal(a.get_state(),b.get_state()))


if __name__=='__main__':unittest.main()
