"""Unit tests that need no Gym run (fast)."""

import math

import numpy as np
import pytest
import torch

from step_mppi.config import UnresolvedConfigError, load_config, req
from step_mppi.dynamics.integrators import rk4_step
from step_mppi.dynamics.single_track import VehicleParams, st_dynamics

BASE = "configs/default.yaml"
PROV = "configs/provisional_test.yaml"


def test_default_config_marks_open_decisions():
    cfg = load_config(BASE)
    assert "action.a_max" in cfg.unresolved()
    with pytest.raises(UnresolvedConfigError):
        req(cfg.action.a_max, "action.a_max")
    assert load_config(BASE, PROV).unresolved() == []


def test_torch_dynamics_match_gym():
    gym_dyn = pytest.importorskip("f110_gym.envs.dynamic_models")
    cfg = load_config(BASE)
    p = VehicleParams.from_config(cfg.vehicle)
    gp = cfg.vehicle.gym_params()
    args = [gp[k] for k in ["mu", "C_Sf", "C_Sr", "lf", "lr", "h", "m", "I", "s_min", "s_max", "sv_min",
                            "sv_max", "v_switch", "a_max", "v_min", "v_max"]]
    rng = np.random.default_rng(1)
    for _ in range(300):
        v = rng.choice([rng.uniform(-0.6, 0.6), rng.uniform(0.5, 12)])
        x = np.array([rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-0.45, 0.45), v,
                      rng.uniform(-3, 3), rng.uniform(-3, 3), rng.uniform(-0.3, 0.3)])
        u = np.array([rng.uniform(-5, 5), rng.uniform(-12, 12)])
        f = gym_dyn.vehicle_dynamics_st(x, u, *args)
        assert np.allclose(st_dynamics(torch.tensor(x), torch.tensor(u), p).numpy(), f, atol=1e-9)
        k1 = f
        k2 = gym_dyn.vehicle_dynamics_st(x + 0.005 * k1, u, *args)
        k3 = gym_dyn.vehicle_dynamics_st(x + 0.005 * k2, u, *args)
        k4 = gym_dyn.vehicle_dynamics_st(x + 0.01 * k3, u, *args)
        xn = x + 0.01 * (k1 + 2 * k2 + 2 * k3 + k4) / 6
        assert np.allclose(rk4_step(torch.tensor(x), torch.tensor(u), p, 0.01).numpy(), xn, atol=1e-9)


def test_step_mppi_layer_matches_paper_jacobians():
    """Autograd through softmax-weighted averaging == paper eqs. (diff_u_phi), (diff_u_lambda)."""
    torch.manual_seed(0)
    K, F = 16, 5
    u = torch.randn(K, 2, dtype=torch.float64)
    g = torch.rand(K, F, dtype=torch.float64)            # features g^(k) = d c / d phi
    phi = torch.rand(F, dtype=torch.float64, requires_grad=True)
    lam = torch.tensor(0.7, dtype=torch.float64, requires_grad=True)

    def layer(phi, lam):
        s = g @ phi
        w = torch.softmax(-s / lam, 0)
        return (w.unsqueeze(-1) * u).sum(0)

    J_phi, J_lam = torch.autograd.functional.jacobian(layer, (phi, lam))
    with torch.no_grad():
        s = g @ phi
        w = torch.softmax(-s / lam, 0)
        gbar = (w.unsqueeze(-1) * g).sum(0)
        paper_phi = -(1 / lam) * sum(w[k] * torch.outer(u[k], g[k] - gbar) for k in range(K))
        sbar = (w * s).sum()
        paper_lam = (1 / lam ** 2) * sum(w[k] * u[k] * (s[k] - sbar) for k in range(K))
    assert torch.allclose(J_phi, paper_phi, atol=1e-10)
    assert torch.allclose(J_lam, paper_lam, atol=1e-10)


def test_learned_param_parameterisation():
    from step_mppi.mppi.learned_params import StepMPPIParams

    p = StepMPPIParams(["a", "b", "c"], {"a": 2, "b": 1, "c": 1}, 0.3)
    assert torch.allclose(p.weights, torch.tensor([0.5, 0.25, 0.25]))
    assert math.isclose(float(p.temperature), 0.3, rel_tol=1e-5)
    assert float(p.weights.sum()) == pytest.approx(1.0)


def test_adapter_integrates_and_clips():
    from step_mppi.env.action_adapter import ActionAdapter

    cfg = load_config(BASE, PROV)
    ad = ActionAdapter(cfg)
    cmd = ad.to_gym(torch.tensor([[2.0, 1.0]]), torch.tensor([3.0]), torch.tensor([[0.1, 2.0]]))
    assert torch.allclose(cmd, torch.tensor([[0.1 + 0.05, 3.0 + 0.1]]))
    cmd = ad.to_gym(torch.tensor([[-100.0, 100.0]]), torch.tensor([3.0]), torch.tensor([[0.4, 2.0]]))
    assert float(cmd[0, 0]) == pytest.approx(cfg.vehicle.s_max)
    assert float(cmd[0, 1]) == pytest.approx(cfg.adapter.speed_cmd_min)


def _synthetic_batch(system, B, cfg):
    from step_mppi.types import PrivilegedInfo, TrainingBatch
    from step_mppi.observation.builder import body_velocity

    rl = system.raceline
    idx = torch.arange(B) * 37 % rl.n
    x0 = torch.zeros(B, 7)
    x0[:, 0], x0[:, 1], x0[:, 4], x0[:, 3] = rl.x[idx], rl.y[idx], rl.psi[idx], 3.0
    L = cfg.observation.command_history.length
    return TrainingBatch(x0=x0, lidar=torch.rand(B, 90), lidar_points=torch.randn(B, 90, 2) * 3 + x0[:, None, :2],
                         lidar_mask=torch.ones(B, 90, dtype=torch.bool),
                         cmd_history0=torch.tensor([[0.0, 3.0]] * L).expand(B, L, 2).clone(),
                         body_vel0=body_velocity(x0), s0=rl.s[idx],
                         privileged=PrivilegedInfo(torch.tensor([[[0.0, 0.0, 0.0, 0.3, 0.3]]]).expand(B, 1, 5).clone(),
                                                   torch.ones(B, 1, dtype=torch.bool)))


def test_rollout_shapes_and_gradients_reach_all_learned_parameters():
    from step_mppi.system import build_system
    from step_mppi.training.objective import LongHorizonObjective
    from step_mppi.training.rollout import rollout

    cfg = load_config(BASE, PROV)
    system = build_system(cfg)
    B, H, K = 3, 4, 8
    batch = _synthetic_batch(system, B, cfg)
    ro, ent = rollout(system, batch, H, K, 0.6)
    assert ro.states.shape == (B, H + 1, 7) and ro.actions.shape == (B, H, 2)
    assert ro.stds.shape == (B, H, 2) and ent.shape == (B, H) and ro.s_ref.shape == (B, H + 1)
    loss, _ = LongHorizonObjective(cfg, system.raceline)(ro, ent, batch.privileged)
    loss.backward()
    assert system.params.phi_raw.grad is not None and torch.isfinite(system.params.phi_raw.grad).all()
    assert system.params.lambda_raw.grad is not None and torch.isfinite(system.params.lambda_raw.grad)
    grads = [p.grad for p in system.policy.parameters()]
    assert all(g is not None and torch.isfinite(g).all() for g in grads)
    # LiDAR input is held fixed through the rollout (decision Q8): no gradient path to it
    assert not batch.lidar.requires_grad


V3 = "configs/v3_base.yaml"


def test_gym_pid_actuator_matches_gym_speed():
    """gym_pid model reproduces Gym's speed exactly over one control step (steering within chatter)."""
    pytest.importorskip("f110_gym")
    from step_mppi.env.gym_env import F110GymEnv
    from step_mppi.system import build_system

    cfg = load_config(BASE, PROV, V3)
    s = build_system(cfg)
    env = F110GymEnv(cfg, seed=0)
    rl = s.raceline
    env.reset((float(rl.x[10]), float(rl.y[10]), float(rl.psi[10])), v=3.0)
    prev = torch.tensor([[0.0, 3.0]])
    rng = np.random.default_rng(0)
    for t in range(15):
        x = torch.tensor(env.true_state(), dtype=torch.float32).unsqueeze(0)
        u = torch.tensor([[rng.uniform(-6, 6), rng.uniform(-1, 1)]], dtype=torch.float32)
        cmd = s.adapter.to_gym(u, x[:, 3], prev)
        xp = s.model(x, u, prev)[0].double().numpy()
        _, info = env.step_control(float(cmd[0, 0]), float(cmd[0, 1]))
        if info.collided:      # Gym zeroes the speed on collision
            break
        xg = env.true_state()
        if t > 0:
            assert abs(xp[3] - xg[3]) < 1e-4
            assert np.hypot(xp[0] - xg[0], xp[1] - xg[1]) < 2e-3
        prev = cmd


def test_v3_rollout_gradients_reach_all_learned_parameters():
    from step_mppi.system import build_system
    from step_mppi.training.objective import LongHorizonObjective
    from step_mppi.training.rollout import rollout

    cfg = load_config(BASE, PROV, V3)
    cfg.objective.Q = {"pos": 0.2, "heading": 0.2, "speed": 0.2, "progress": 0.5}
    system = build_system(cfg)
    B = 3
    batch = _synthetic_batch(system, B, cfg)
    batch.obstacle_points = batch.lidar_points.clone()
    batch.obstacle_mask = batch.lidar_mask.clone()
    ro, ent = rollout(system, batch, 4, 8, 0.85)
    loss, logs = LongHorizonObjective(cfg, system.raceline, system.footprint, system.map_geom)(
        ro, ent, batch.privileged)
    assert {"pen_obstacle_fp", "pen_wall_fp", "progress"} <= set(logs)
    loss.backward()
    assert torch.isfinite(system.params.phi_raw.grad).all() and torch.isfinite(system.params.lambda_raw.grad)
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in system.policy.parameters())
