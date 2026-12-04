"""링 경로 (θ, v) B-spline 스무딩. 행렬을 미리 계산해 두고 주행·학습 때는 곱셈 한 번.

경로는 링 반지름 r_i (고정)에서의 θ(r), v(r) 이라 데이터 위치가 고정 → 최소제곱 맞춤 전체가 고정 행렬.
    3차 clamped B-spline, 제어점 m 개, 내부 노트는 데이터 r 의 분위수.
    A (N×m) = 데이터 위치 기저값, W = 데이터 가중치, D = 제어점 2차 차분 (λ = P-spline 세기)
    G = (AᵀWA + λDᵀD)⁻¹ AᵀW (m×N)          제어점 = G · 데이터
    S_ring  = A_ring G   (n×N)              링 위치 값 (MPPI 샘플·비용용, 링 수 그대로)
    S_dense = E G        (M×N)              촘촘한 출력 점 (PP 로 보낼 경로)
θ 채널은 origin=True 면 차 위치 (r=0, θ=0) 가상점을 데이터에 추가 (값이 0 이라 행렬의 열에서 빠짐 = 가중치만 줌).
v 채널은 가상점 없이 링 값만 맞춤 (smooth_v=False 면 링 그대로, 촘촘한 점은 선형 보간).
"""

from __future__ import annotations

import numpy as np
import torch
from scipy.interpolate import BSpline


def _clamped_knots(u: np.ndarray, m: int, deg: int) -> np.ndarray:
    n_int = m - deg - 1
    assert n_int >= 0, f"제어점 {m} < 차수 {deg} + 1"
    lo, hi = float(u.min()), float(u.max())
    inner = np.quantile(u, np.linspace(0, 1, n_int + 2)[1:-1]) if n_int else np.zeros(0)
    return np.r_[[lo] * (deg + 1), inner, [hi] * (deg + 1)]


def _design(t: np.ndarray, deg: int, x: np.ndarray) -> np.ndarray:
    x = np.clip(x, t[deg], t[-deg - 1])
    return BSpline.design_matrix(x, t, deg).toarray()


def _fit_matrix(r_data: np.ndarray, w: np.ndarray, m: int, lam: float, deg: int):
    """데이터 위치 r_data, 가중치 w → (노트, G (m×N))."""
    m = min(m, len(r_data))                       # 데이터보다 제어점이 많으면 보간
    d = min(deg, m - 1)
    t = _clamped_knots(r_data, m, d)
    A = _design(t, d, r_data)
    Dm = np.diff(np.eye(m), 2, axis=0) if m >= 3 else np.zeros((0, m))
    H = A.T @ (w[:, None] * A) + lam * Dm.T @ Dm
    G = np.linalg.solve(H, A.T * w[None])
    return t, d, G


class BSplineSmoother:
    def __init__(self, radii, n_ctrl: int = 6, lam: float = 0.0, origin: bool = True, w_origin: float = 1.0,
                 smooth_v: bool = True, dense_step: float = 0.15, deg: int = 3):
        r = np.asarray(torch.as_tensor(radii).cpu(), dtype=np.float64)
        n = len(r)
        self.n, self.n_ctrl, self.lam, self.origin, self.smooth_v = n, n_ctrl, lam, origin, smooth_v
        # θ: (가상 원점 +) 링
        r_th = np.r_[0.0, r] if origin else r
        w_th = np.r_[w_origin, np.ones(n)] if origin else np.ones(n)
        t, d, G = _fit_matrix(r_th, w_th, n_ctrl, lam, deg)
        if origin:
            G = G[:, 1:]                                   # 원점 값 θ = 0 → 열 제거
        self.r_dense = np.arange(r[0], r[-1] + 1e-9, dense_step) if dense_step else r.copy()
        if self.r_dense[-1] < r[-1] - 1e-6:
            self.r_dense = np.r_[self.r_dense, r[-1]]
        S_th_ring = _design(t, d, r) @ G
        S_th_dense = _design(t, d, self.r_dense) @ G
        # v
        if smooth_v:
            tv, dv, Gv = _fit_matrix(r, np.ones(n), n_ctrl, lam, deg)
            S_v_ring = _design(tv, dv, r) @ Gv
            S_v_dense = _design(tv, dv, self.r_dense) @ Gv
        else:
            S_v_ring = np.eye(n)
            S_v_dense = np.stack([np.interp(self.r_dense, r, e) for e in np.eye(n)], 1)
        f = lambda a: torch.tensor(a, dtype=torch.float32)
        self.S = {"ring": (f(S_th_ring), f(S_v_ring)), "dense": (f(S_th_dense), f(S_v_dense))}
        self.radii_dense = f(self.r_dense)

    def apply(self, x: torch.Tensor, where: str = "ring") -> torch.Tensor:
        """x (..., n, 2) (θ, v) → (..., n 또는 M, 2)."""
        St, Sv = (s.to(x.device, x.dtype) for s in self.S[where])
        th = torch.einsum("on,...n->...o", St, x[..., 0])
        v = torch.einsum("on,...n->...o", Sv, x[..., 1])
        return torch.stack([th, v], -1)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return self.apply(x, "ring")


def make_smoother(spec: dict | None, radii) -> BSplineSmoother | None:
    """config planner.spline: {mode, n_ctrl, lam, origin, w_origin, smooth_v, dense_step}. mode none/없음 → None."""
    if not spec or spec.get("mode", "none") == "none" and not spec.get("dense"):
        return None
    return BSplineSmoother(radii, n_ctrl=int(spec.get("n_ctrl", 6)), lam=float(spec.get("lam", 0.0)),
                           origin=bool(spec.get("origin", True)), w_origin=float(spec.get("w_origin", 1.0)),
                           smooth_v=bool(spec.get("smooth_v", True)), dense_step=float(spec.get("dense_step", 0.15)))


# ---------------------------------------------------------------- Biased-MPPI 보조 후보 (2026-12-01)
def _bezier3(u: torch.Tensor, c0, c1, c2, c3):
    """clamped 3차 B-spline (제어점 4개 = 베지어) 값. u ∈ [0, 1]."""
    a = 1 - u
    return a ** 3 * c0 + 3 * a ** 2 * u * c1 + 3 * a * u ** 2 * c2 + u ** 3 * c3


def ancillary_paths(rl_ego: torch.Tensor, radii: torch.Tensor, offsets, ramp: float = 2.0, vscales=(1.0,)):
    """레이스라인에서 횡으로 d 만큼 옮긴 B-spline 후보 경로들 (Biased-MPPI 의 보조 제어기 제안).

    rl_ego (B, k, 3) 라이다 기준 레이스라인 (x, y, v). 차의 지금 횡오차 d0 (원점의 레이스라인 투영) 에서
    목표 오프셋 d 까지 호 길이 s ∈ [0, ramp] 동안 3차 B-spline (제어점 d0, d0, d, d) 로 옮기고 그 뒤는 d 유지.
    각 링과 처음 만나는 점의 (θ, v·scale). 반환 (B, A, n, 2), A = len(offsets) × len(vscales).
    """
    from mppi_sampling import project_on_raceline
    import train as _t   # raceline_targets
    xy, v = rl_ego[..., :2], rl_ego[..., 2]
    B, k, _ = xy.shape
    seg = xy[:, 1:] - xy[:, :-1]
    tan = torch.cat([seg, seg[:, -1:]], 1)
    tan = tan / tan.norm(dim=-1, keepdim=True).clamp_min(1e-6)
    nrm = torch.stack([-tan[..., 1], tan[..., 0]], -1)                         # 왼쪽 +
    s_pt = torch.cat([xy.new_zeros(B, 1), seg.norm(dim=-1).cumsum(1)], 1)    # 레이스라인 첫 점부터 호 길이
    s0, d0, _, _ = project_on_raceline(xy.new_zeros(B, 1, 2), rl_ego)        # 차(원점)의 투영
    s0, d0 = s0[:, 0], d0[:, 0]
    u = ((s_pt - s0[:, None]) / ramp).clamp(0, 1)                             # (B, k)
    out = []
    for d in offsets:
        dd = torch.full_like(d0, float(d))
        off = _bezier3(u, d0[:, None], d0[:, None], dd[:, None], dd[:, None])  # (B, k)
        p = xy + off[..., None] * nrm
        for sc in vscales:
            out.append(_t.raceline_targets(torch.cat([p, v[..., None]], -1), radii, sc))
    return torch.stack(out, 1)
