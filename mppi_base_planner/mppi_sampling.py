"""극좌표 링 경로의 MPPI: 정책 가우시안에서 K 개 경로를 뽑고, PathCost 로 채점해 softmax(−cost/λ) 가중평균."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# 비용 항목 이름 (PathCost.features 순서)
FEATURES = (
    "raceline_lat",   # 레이스라인 추종: 각 점과 레이스라인 사이 거리²
    "raceline_speed", # 레이스라인 추종: 레이스라인 속도 × raceline_speed_scale 보다 느린 만큼²
    "collision",      # 장애물·벽: 경로 선분이 라이다 점에서 collision_margin 안으로 들어온 양² (속도가 빠를수록 큼)
    "curvature",      # 동역학: 곡률이 kappa_max 를 넘은 양
    "lat_accel",      # 동역학: 횡가속도 v²κ 가 a_lat_max 를 넘은 양
    "long_accel",     # 동역학: 링 사이 가감속이 a_max / a_brake 를 넘은 양
    "smooth_theta",   # 부드러움: 인접 링 사이 Δθ² (+ 가까운 링이 원호에서 벗어난 각도²)
    "smooth_v",       # 부드러움: 인접 링 사이 Δv²
    "speed_reward",   # 속도 보상: 평균 속도가 빠를수록 cost 감소 (음수)
)

# 항목을 대략 같은 크기로 맞추는 고정 스케일 (값 / scale). 가중치는 설정 파일에서.
DEFAULT_SCALES = {
    "raceline_lat": 0.25, "raceline_speed": 4.0, "collision": 0.01,
    "curvature": 1.0, "lat_accel": 4.0, "long_accel": 4.0,
    "smooth_theta": 0.05, "smooth_v": 1.0, "speed_reward": 1.0,
}


def polar_to_xy(theta: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    """링 위 각도 θ (차 기준, 정면 0, 왼쪽 +) (..., n) → 차 기준 (x, y) (..., n, 2)."""
    return torch.stack([radii * torch.cos(theta), radii * torch.sin(theta)], dim=-1)


def project_on_raceline(points: torch.Tensor, raceline: torch.Tensor):
    """점들을 차 앞쪽 레이스라인 꺾은선 (k 개 점) 에 수직으로 내린다. 모두 차 기준 좌표 [m].

    points (B, ..., 2), raceline (B, k, 3) = 관측 "rl" (x, y, v).
    반환 (각각 (B, ...)): s = 첫 점부터 꺾은선을 따라 잰 거리, d = 부호 있는 횡거리 (왼쪽 +),
    dist2 = 가장 가까운 선분까지 거리², v_ref = 투영점의 레이스라인 속도 (선분 양 끝 선형 보간).
    """
    batch, mid_shape = points.shape[0], points.shape[1:-1]
    pt = points.reshape(batch, -1, 1, 2)                                         # (B, P, 1, 2)
    a = raceline[:, :-1, :2].unsqueeze(1)                                        # (B, 1, k-1, 2) 선분 시작점
    ab = (raceline[:, 1:, :2] - raceline[:, :-1, :2]).unsqueeze(1)               # (B, 1, k-1, 2) 선분 벡터
    len2 = (ab ** 2).sum(-1).clamp_min(1e-9)
    ap = pt - a                                                                  # (B, P, k-1, 2)
    t = ((ap * ab).sum(-1) / len2).clamp(0.0, 1.0)                               # 선분 위 위치 (0 = 시작, 1 = 끝)
    d2_all = ((ap - t.unsqueeze(-1) * ab) ** 2).sum(-1)                          # (B, P, k-1)
    j = d2_all.argmin(-1, keepdim=True)                                          # 가장 가까운 선분
    cross = ab[..., 0] * ap[..., 1] - ab[..., 1] * ap[..., 0]                    # 왼쪽이면 +
    d = (cross / len2.sqrt()).gather(-1, j).squeeze(-1)
    dist2 = d2_all.gather(-1, j).squeeze(-1)
    tj = t.gather(-1, j).squeeze(-1)
    j = j.squeeze(-1)
    seg_len = len2.squeeze(1).sqrt()                                             # (B, k-1)
    seg_s = F.pad(seg_len.cumsum(-1), (1, 0))[:, :-1]                            # 선분 시작점까지 누적 거리
    s = seg_s.gather(-1, j) + tj * seg_len.gather(-1, j)
    v0, v1 = raceline[:, :-1, 2].gather(-1, j), raceline[:, 1:, 2].gather(-1, j)
    v_ref = v0 + tj * (v1 - v0)
    return tuple(z.reshape(batch, *mid_shape) for z in (s, d, dist2, v_ref))


def segment_point_dist(seg_a: torch.Tensor, seg_b: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """선분마다 가장 가까운 점까지 거리. seg_a, seg_b (B, K, n, 2), pts (B, M, 2) → (B, K, n)."""
    ab = (seg_b - seg_a).unsqueeze(-2)                           # (B, K, n, 1, 2)
    ap = pts[:, None, None] - seg_a.unsqueeze(-2)                # (B, K, n, M, 2)
    t = ((ap * ab).sum(-1) / (ab ** 2).sum(-1).clamp_min(1e-9)).clamp(0.0, 1.0)
    d2 = ((ap - t.unsqueeze(-1) * ab) ** 2).sum(-1)              # (B, K, n, M)
    return (d2.min(-1).values + 1e-9).sqrt()


class PathCost(nn.Module):
    """샘플 경로마다 cost = Σ_f w_f · feature_f / scale_f + 버블 차단항. 가중치는 설정 파일의 고정값.

    경로 = 차 (원점) → 링 1 점 → ... → 링 n 점 을 잇는 꺾은선 (차 기준 좌표).
    버블: 라이다 점 (벽 + 장애물) 마다 반지름 bubble_radius 원을 씌우고, 경로 선분이 그 안에 들어가면
    block_cost · (1 + 침범 깊이² 합 / 0.01) 을 더한다 → 그 샘플은 MPPI 가중치가 사실상 0.
    """

    def __init__(self, radii, beam_angles, features=FEATURES, scales=None, weights=None,
                 bubble_radius: float = 0.3,        # 라이다 점 버블 반지름 [m]
                 block_cost: float = 100.0,         # 버블 침범 샘플에 더하는 차단 cost
                 collision_margin: float = 0.6,     # 경로 선분과 라이다 점 사이 여유 [m]
                 collision_v_ref: float = 10.0,     # collision_i = (collision_a + (v_i / v_ref)²) · relu(여유 − d_i)²
                 collision_a: float = 1.0,          #   → 느리면 가까워도 덜 벌 (장애물 근처 감속 유도)
                 kappa_min_r: float = 0.8,          # 곡률: 이 반지름 안쪽 링은 첫 바깥 링까지의 원호 곡률을 같이 씀
                 kappa_min_seg: float = 0.25,       # 곡률: 세 점 곡률은 두 선분이 이 길이 이상일 때만 (짧으면 노이즈)
                 near_arc_weight: float = 10.0,     # 가까운 링이 (헤딩 접선, 첫 바깥 링 점) 원호에서 벗어난 각도² 배수
                 raceline_speed_scale: float = 1.1, # raceline_speed 목표 = 레이스라인 속도 × 이 배율
                 kappa_max: float = 1.16,           # 최대 곡률 [1/m] (tan(0.4189) / 휠베이스 0.33 보다 약간 작게)
                 a_lat_max: float = 14.0,           # 허용 횡가속도 [m/s²]
                 a_max: float = 1000.0,             # 허용 가속 [m/s²] (1000 = 사실상 끔)
                 a_brake: float = 9.51,             # 허용 감속 [m/s²] (Gym a_max)
                 v_max: float = 10.0):              # 속도 보상 정규화 [m/s]
        super().__init__()
        self.features = tuple(features)
        sc = {**DEFAULT_SCALES, **(scales or {})}
        self.register_buffer("radii", torch.as_tensor(radii, dtype=torch.float32))
        self.register_buffer("beam_angles", torch.as_tensor(beam_angles, dtype=torch.float32))
        self.register_buffer("scales", torch.tensor([sc[f] for f in self.features]))
        w = weights or {}
        self.register_buffer("w", torch.tensor([float(w.get(f, 1.0 / len(self.features))) for f in self.features]))
        self.bubble_radius, self.block_cost = bubble_radius, block_cost
        self.collision_margin, self.collision_v_ref, self.collision_a = collision_margin, collision_v_ref, collision_a
        self.kappa_min_r, self.kappa_min_seg, self.near_arc_weight = kappa_min_r, kappa_min_seg, near_arc_weight
        self.raceline_speed_scale = raceline_speed_scale
        self.kappa_max, self.a_lat_max, self.a_max, self.a_brake, self.v_max = kappa_max, a_lat_max, a_max, a_brake, v_max

    def feature_values(self, samples: torch.Tensor, ctx: dict) -> dict:
        """samples (B, K, n, 2) [..., 0] = θ, [..., 1] = v → 항목별 값 (정규화 전) 각각 (B, K).
        ctx: v0 (B,) 현재 속도, raceline (B, k, 3) 차 기준 레이스라인, scan (B, 90) 라이다 거리."""
        theta, v = samples[..., 0], samples[..., 1]
        B, K, n = theta.shape
        pts = polar_to_xy(theta, self.radii)                                  # (B, K, n, 2)
        verts = torch.cat([pts.new_zeros(B, K, 1, 2), pts], dim=2)            # 원점 (차) 포함
        seg_a, seg_b = verts[:, :, :-1], verts[:, :, 1:]                      # 선분 n 개
        seg = seg_b - seg_a
        seg_len = seg.norm(dim=-1).clamp_min(1e-6)                            # (B, K, n)
        out = {}

        # --- 레이스라인 추종 ---
        _, _, dist2, v_ref = project_on_raceline(pts, ctx["raceline"])
        out["raceline_lat"] = dist2.sum(-1)
        out["raceline_speed"] = F.relu(self.raceline_speed_scale * v_ref - v).pow(2).sum(-1)   # 느릴 때만 벌

        # --- 장애물·벽: 선분 i (링 i-1 → i) 가 라이다 점에 margin 보다 가까우면, 빠를수록 크게 ---
        scan = ctx["scan"]
        lidar_xy = torch.stack([scan * torch.cos(self.beam_angles), scan * torch.sin(self.beam_angles)], -1)
        clearance = segment_point_dist(seg_a, seg_b, lidar_xy)                # (B, K, n)
        near = F.relu(self.collision_margin - clearance).pow(2)
        out["collision"] = ((self.collision_a + (v / self.collision_v_ref) ** 2) * near).sum(-1)
        out["bubble"] = F.relu(self.bubble_radius - clearance).pow(2).sum(-1)   # 가중합에는 안 들어감 (차단항)

        # --- 동역학: 곡률 = max(헤딩 접선 원호로 링 점까지 2|sinθ|/r, 길이가 충분한 연속 세 점 곡률) ---
        a, b = seg[:, :, :-1], seg[:, :, 1:]
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        k_rest = 2.0 * cross / (seg_len[..., :-1] * seg_len[..., 1:] * (a + b).norm(dim=-1).clamp_min(1e-6))
        arc = 2.0 * torch.sin(theta).abs() / self.radii
        k_in = int((self.radii < self.kappa_min_r).sum())
        if 0 < k_in < n:   # 반지름이 작은 링은 일정 이상 거리 (첫 바깥 링) 의 원호 곡률을 쓰도록 바꿈
            arc = torch.cat([arc[..., k_in:k_in + 1].expand(*arc.shape[:-1], k_in), arc[..., k_in:]], dim=-1)
        # 세 점 곡률 구할 때 두 선분 길이가 짧으면 비용 계산 때 제외
        long_enough = (seg_len[..., :-1] >= self.kappa_min_seg) & (seg_len[..., 1:] >= self.kappa_min_seg)
        kappa = torch.maximum(arc, F.pad(torch.where(long_enough, k_rest.abs(), torch.zeros_like(k_rest)), (1, 0)))
        out["curvature"] = F.relu(kappa - self.kappa_max).sum(-1)           # 최종 곡률이 kappa_max 보다 크면 페널티
        out["lat_accel"] = F.relu(v ** 2 * kappa - self.a_lat_max).sum(-1)  # 횡가속도가 최대보다 크면 페널티
        # 목표 속도까지 도달하기 위한 가감속 a = (v_i² − v_{i-1}²) / (2 · 링 사이 거리 (r_i − r_{i-1})), 첫 구간은 현재 속도 v0 에서
        v_prev = torch.cat([ctx["v0"][:, None, None].expand(B, K, 1), v[..., :-1]], dim=-1)
        acc = (v ** 2 - v_prev ** 2) / (2.0 * torch.diff(self.radii, prepend=self.radii.new_zeros(1)))
        out["long_accel"] = (F.relu(acc - self.a_max) + F.relu(-acc - self.a_brake)).sum(-1)

        # --- 부드러움 (+ 가까운 링은 헤딩에 접하고 첫 바깥 링 점을 지나는 원호 위에) ---
        out["smooth_theta"] = theta.diff(dim=-1).pow(2).sum(-1)
        if 0 < k_in < n and self.near_arc_weight > 0:
            kap = 2.0 * torch.sin(theta[..., k_in]) / self.radii[k_in]
            th_arc = torch.asin((kap[..., None] * self.radii[:k_in] / 2.0).clamp(-1.0, 1.0))
            out["smooth_theta"] = out["smooth_theta"] + self.near_arc_weight * (theta[..., :k_in] - th_arc).pow(2).sum(-1)
        out["smooth_v"] = v.diff(dim=-1).pow(2).sum(-1)
        out["speed_reward"] = -v.mean(-1) / self.v_max
        return out

    def forward(self, samples: torch.Tensor, ctx: dict) -> torch.Tensor:
        """(B, K, n, 2) 샘플 → (B, K) cost."""
        f = self.feature_values(samples, ctx)
        cost = (torch.stack([f[name] for name in self.features], dim=-1) / self.scales * self.w).sum(-1)
        if self.bubble_radius > 0:
            pen = f["bubble"]
            cost = cost + torch.where(pen > 0, self.block_cost * (1.0 + pen / 0.01), torch.zeros_like(pen))
        return cost


# ------------------------------------------------------------------------------ 샘플링 노이즈
_BSPLINE_BASIS = {}


def bspline_basis(n: int, m: int, device=None, dtype=None) -> torch.Tensor:
    """(n, m) 링 θ 노이즈 = 기저 @ 제어점 z (z = 정규 m 개의 누적합 / √m, 랜덤워크).
    3차 clamped B-spline (노트 = 링 번호 균일). 행마다 크기를 smooth 노이즈와 같은 √((i+1)/n) 로 맞춤
    → 링별 표준편차는 smooth 와 같고 모양만 매끄러움."""
    key = (n, m, str(device), dtype)
    if key not in _BSPLINE_BASIS:
        from scipy.interpolate import BSpline
        u = np.arange(n, dtype=np.float64)
        deg = min(3, m - 1)
        inner = np.quantile(u, np.linspace(0, 1, m - deg + 1)[1:-1]) if m - deg - 1 else np.zeros(0)
        t = np.r_[[u.min()] * (deg + 1), inner, [u.max()] * (deg + 1)]
        A = BSpline.design_matrix(np.clip(u, t[deg], t[-deg - 1]), t, deg).toarray()
        A = A @ (np.tril(np.ones((m, m))) / np.sqrt(m))
        A = A / np.sqrt((A ** 2).sum(1, keepdims=True)) * np.sqrt((np.arange(n) + 1) / n)[:, None]
        _BSPLINE_BASIS[key] = torch.tensor(A, dtype=dtype or torch.float32, device=device)
    return _BSPLINE_BASIS[key]


def sample_noise(shape, generator=None, kind: str = "smooth_vshift", device=None, dtype=None) -> torch.Tensor:
    """표준 정규 노이즈 (B, K, n, 2) [..., 0] = θ, [..., 1] = v.

    iid            링마다 독립
    smooth         링 방향 누적합 / √n (랜덤워크): i 번째 링 표준편차 √((i+1)/n), 가까운 링은 조금·먼 링은 크게
    smooth_vshift  θ 는 smooth, v 는 (샘플마다 전 링 공통 이동 + smooth) / √2 → 가까운 링 속도도 탐색 (학습 기본)
    bspline{m}_vshift  θ 를 B-spline 제어점 m 개로 (매끄럽게 휘는 경로), v 는 smooth_vshift 와 같음
    mixbs{m}_vshift    샘플 절반 smooth_vshift + 절반 bspline{m}_vshift (주행 기본: mixbs5_vshift)
    """
    if kind.startswith("mixbs"):
        K = shape[-3]
        h = K - int(round(K * 0.5))
        a = sample_noise((*shape[:-3], h, *shape[-2:]), generator, "smooth_vshift", device, dtype)
        b = sample_noise((*shape[:-3], K - h, *shape[-2:]), generator, "bspline" + kind[len("mixbs"):], device, dtype)
        return torch.cat([a, b], dim=-3)
    if kind.startswith("bspline"):
        m = int(kind[len("bspline"):].split("_")[0])
        n = shape[-2]
        zc = torch.randn((*shape[:-2], m), generator=generator, device=device, dtype=dtype)
        zt = zc @ bspline_basis(n, m, device=zc.device, dtype=zc.dtype).T                        # (..., n)
        zv = torch.randn((*shape[:-2], n), generator=generator, device=device, dtype=dtype).cumsum(-1) / n ** 0.5
        shift = torch.randn((*shape[:-2], 1), generator=generator, device=device, dtype=dtype)
        return torch.stack([zt, (shift + zv) * 0.5 ** 0.5], dim=-1)
    z = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    if kind in ("smooth", "smooth_vshift"):
        z = z.cumsum(dim=-2) / shape[-2] ** 0.5
    if kind == "smooth_vshift":
        shift = torch.randn((*shape[:-2], 1), generator=generator, device=device, dtype=dtype)   # (B, K, 1)
        z = torch.stack([z[..., 0], (shift + z[..., 1]) * 0.5 ** 0.5], dim=-1)
    return z


def sample_and_average(mean: torch.Tensor, var: torch.Tensor, K: int, ctx: dict, cost_fn, lam: float = 1.0,
                       generator: torch.Generator | None = None, noise: str = "smooth_vshift"):
    """배치마다 K 개 경로를 뽑아 softmax(−cost / λ) 가중평균.

    mean, var (B, n, 2) → path (B, n, 2), samples (B, K, n, 2), costs (B, K), weights (B, K)
    """
    eps = sample_noise((mean.shape[0], K, *mean.shape[1:]), generator, noise, mean.device, mean.dtype)
    samples = mean.unsqueeze(1) + var.sqrt().unsqueeze(1) * eps
    costs = cost_fn(samples, ctx)
    weights = torch.softmax(-costs / lam, dim=1)
    return (weights[..., None, None] * samples).sum(dim=1), samples, costs, weights
