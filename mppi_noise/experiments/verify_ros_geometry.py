"""Check the real ROS Wpnt conversion against the numerical experiment adapter.

This is an interface check, not a full ROS driving evaluation.
Run after sourcing Humble and the course workspace.
"""
from pathlib import Path
import sys
import numpy as np
import torch
from builtin_interfaces.msg import Time

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO/'mppi_planner'))
from ros_node import local_waypoints
from native_controller import waypoints
from mppi_noise.controller_cost import controller_curvature


def main():
    radii = .4*1.3**np.arange(10)
    for seed in range(20):
        rng = np.random.default_rng(seed)
        theta = rng.normal(0, .04, 10)
        speeds = rng.uniform(0, 7, 10)
        xy = np.c_[radii*np.cos(theta), radii*np.sin(theta)]
        pose = [2., -3., .4]
        message = local_waypoints(xy, speeds, pose, .27, Time())
        actual = np.array([[w.x_m, w.y_m, w.vx_mps, 0., w.s_m,
                            w.kappa_radpm, w.psi_rad, w.ax_mps2] for w in message.wpnts])
        numerical = waypoints(xy, speeds, pose, .27)
        np.testing.assert_allclose(actual, numerical, rtol=1e-10, atol=1e-10)
        samples = torch.tensor(np.c_[theta, speeds])[None, None]
        curvature = controller_curvature(samples, torch.tensor(radii))[0, 0].numpy()
        np.testing.assert_allclose(curvature, actual[1:, 5], rtol=1e-9, atol=1e-9)
    print('20 real ROS Wpnt conversions match the compiled-CPP experiment input geometry.')
    print('This does not verify ROS timing, subscriptions, localization, or full-stack lap performance.')


if __name__ == '__main__':
    main()
