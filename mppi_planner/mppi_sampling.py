"""MPPI over polar-ring paths: sample K paths from the policy's Gaussian, score them, weighted-average."""

import torch
import torch.nn as nn
import torch.nn.functional as F

# 비용 항목 이름 (PathCost.features 순서와 동일)
FEATURES = (
    "raceline_lat",   # 레이스라인 추종: 각 점과 레이스라인 사이 횡거리²
    "raceline_speed", # 레이스라인 추종: 각 점의 v와 레이스라인 v 차이²
    "collision",      # 장애물·벽: 경로 선분이 라이다 점에서 margin 안으로 들어온 양²
    "obstacle_lat",   # 장애물: 레이스라인 횡방향으로 장애물에 가까이 붙은 양²
    "curvature",      # 동역학: 곡률이 최소 회전반경 한계를 넘은 양²
    "lat_accel",      # 동역학: 횡가속도 v²κ가 한계를 넘은 양²
    "long_accel",     # 동역학: 링 사이 속도 변화에 필요한 가감속이 한계를 넘은 양²
    "smooth_theta",   # 부드러움: 인접 링 사이 Δθ²
    "smooth_v",       # 부드러움: 인접 링 사이 Δv²
    "speed_reward",   # 속도 보상: 평균 속도가 빠를수록 cost 감소 (음수 값)
)

# 각 항목을 대략 같은 크기로 맞추는 고정 스케일 (값 / scale). 학습되는 건 가중치뿐이고 이건 단위 정규화용.
DEFAULT_SCALES = {
    "raceline_lat": 0.25, "raceline_speed": 4.0, "collision": 0.01, "obstacle_lat": 0.05,
    "curvature": 1.0, "lat_accel": 4.0, "long_accel": 4.0,
    "smooth_theta": 0.05, "smooth_v": 1.0, "speed_reward": 1.0,
}


def polar_to_xy(theta: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    """링 위 각도 θ(라이다처럼 차 기준, 정면 0, 왼쪽 +)를 차 기준 (x, y)로 변환.

    theta: (..., n), radii: (n,) -> (..., n, 2)
    """
    return torch.stack([radii * torch.cos(theta), radii * torch.sin(theta)], dim=-1)


def project_on_raceline(p: torch.Tensor, rl: torch.Tensor):
    """점들을 차 기준 레이스라인 꺾은선(k개 점)에 투영.

    p: (B, ..., 2) 차 기준 점, rl: (B, k, 3) 차 기준 레이스라인 (x, y, v)
    반환 (모두 (B, ...)):
      s     — 레이스라인 첫 점부터 투영점까지의 호 길이
      d     — 가장 가까운 선분 기준 부호 있는 횡거리 (왼쪽 +)
      dist2 — 가장 가까운 선분까지의 거리²
      v_ref — 투영점에서 선형 보간한 레이스라인 속도
    """
    B, shape = p.shape[0], p.shape[1:-1]
    q = p.reshape(B, -1, 1, 2)                                   # (B, P, 1, 2)
    a = rl[:, :-1, :2].unsqueeze(1)                              # (B, 1, k-1, 2) 선분 시작점
    ab = (rl[:, 1:, :2] - rl[:, :-1, :2]).unsqueeze(1)           # (B, 1, k-1, 2) 선분 방향
    len2 = (ab ** 2).sum(-1).clamp_min(1e-9)                     # (B, 1, k-1)
    aq = q - a                                                   # (B, P, k-1, 2)
    t = ((aq * ab).sum(-1) / len2).clamp(0.0, 1.0)               # 선분 위 투영 위치 (0~1)
    dist2_all = ((aq - t.unsqueeze(-1) * ab) ** 2).sum(-1)       # (B, P, k-1)
    idx = dist2_all.argmin(-1, keepdim=True)                     # 가장 가까운 선분 (미분 대상 아님)

    cross = ab[..., 0] * aq[..., 1] - ab[..., 1] * aq[..., 0]
    d = (cross / len2.sqrt()).gather(-1, idx).squeeze(-1)
    dist2 = dist2_all.gather(-1, idx).squeeze(-1)
    t = t.gather(-1, idx).squeeze(-1)

    idx = idx.squeeze(-1)                                        # (B, P)
    seg_len = len2.squeeze(1).sqrt()                             # (B, k-1)
    seg_start = F.pad(seg_len.cumsum(-1), (1, 0))[:, :-1]        # 각 선분 시작점의 호 길이
    s = seg_start.gather(-1, idx) + t * seg_len.gather(-1, idx)
    va, vb = rl[:, :-1, 2].gather(-1, idx), rl[:, 1:, 2].gather(-1, idx)
    v_ref = va + t * (vb - va)
    return tuple(z.reshape(B, *shape) for z in (s, d, dist2, v_ref))


def segment_point_dist(seg_a: torch.Tensor, seg_b: torch.Tensor, pts: torch.Tensor) -> torch.Tensor:
    """각 선분에서 가장 가까운 점까지의 거리.

    seg_a, seg_b: (B, K, n, 2) 선분 양 끝, pts: (B, M, 2) -> (B, K, n)
    """
    ab = (seg_b - seg_a).unsqueeze(-2)                           # (B, K, n, 1, 2)
    ap = pts[:, None, None] - seg_a.unsqueeze(-2)                # (B, K, n, M, 2)
    t = ((ap * ab).sum(-1) / (ab ** 2).sum(-1).clamp_min(1e-9)).clamp(0.0, 1.0)
    d2 = ((ap - t.unsqueeze(-1) * ab) ** 2).sum(-1)              # (B, K, n, M)
    return (d2.min(-1).values + 1e-9).sqrt()


class PathCost(nn.Module):
    """샘플 경로 하나하나의 cost. 항목별 가중치는 고정값 (설정 파일에서 지정).

    cost = Σ_f w_f · feature_f / scale_f  +  버블 차단항

    버블: 라이다 점(벽+장애물)마다 반지름 bubble_radius 원을 씌우고, 경로 선분이 그 안에 들어가면
    block_cost · (1 + 침범 깊이²의 합) 을 더한다. 차단된 샘플은 MPPI 가중치가 사실상 0이 되고,
    모든 샘플이 차단되면 덜 침범한 샘플이 남는다. 학습 때는 침범 깊이 항이 경로를 버블 밖으로 민다.

    경로 = 차(원점) → 링 1 점 → ... → 링 n 점 을 잇는 꺾은선. 점과 선분 모두 차 기준 좌표.
    """

    def __init__(self, radii, beam_angles, features=FEATURES, scales=None, weights=None,
                 bubble_radius: float = 0.0,         # 라이다 점 버블 반지름 [m] (0 = 끔)
                 block_cost: float = 1000.0,         # 버블 침범 샘플에 더하는 차단 cost
                 dyn_power: float = 2.0,             # 동역학 한계 초과량의 지수 (2 = 제곱, 1 = 선형: 폭발 방지)
                 obstacle_speed_weight: float = 0.0, # 속도 의존 장애물 여유 항 가중치 (0 = 끔)
                 obstacle_speed_margin: float = 0.3, #   여유 = margin + per_speed · v_i  (장애물 점까지, 벽은 제외)
                 obstacle_speed_per_v: float = 0.06, #   → 빠를수록 장애물에서 멀리, 아니면 그 링 속도를 낮추도록
                 obstacle_depth: float = 0.0,        # 검출 장애물 점 뒤(광선 방향)로 이 깊이까지 가상 점을 더해 버블 적용 [m]
                                                     #   (라이다는 앞면만 봄. 0 = 끔)
                 kappa_mode: str = "menger",         # 곡률: "menger" 모든 구간 (첫 구간은 헤딩 접선 원호)
                                                     #   "robust" 원호 곡률 2|sinθ_i|/r_i (r_i ≥ kappa_min_r) 와
                                                     #   길이 ≥ kappa_min_seg 인 연속 구간의 세 점 곡률 중 큰 값
                                                     #   (가까운 링 사이 0.12~0.2 m 간격의 세 점 곡률은 노이즈라 제외)
                 kappa_min_r: float = 0.8,
                 kappa_min_seg: float = 0.25,
                 near_arc_weight: float = 0.0,       # robust 모드: kappa_min_r 안쪽 링이 (헤딩 접선, 첫 바깥 링 점을 지나는)
                                                     #   원호에서 벗어난 각도² 를 smooth_theta 에 이 배수로 더함
                 raceline_lat_ramp: float = 0.0,     # >0: 레이스라인 횡오차 링별 가중 (r_i / r_max)^ramp (가까운 링은 약하게)
                 accel_dist: str = "segment",        # 가감속 거리: "segment" 선분 길이 / "radial" 링 반지름 차
                                                     #   (radial: 경로를 꺾어 거리를 늘리는 허점 제거)
                 collision_margin: float = 0.3,      # 경로 선분과 라이다 점 사이 최소 여유 [m] (차 반폭 + 여유)
                 obs_lat_width: float = 0.5,         # 장애물과 횡방향으로 이 거리 안이면 페널티 [m]
                 obs_lat_window: float = 1.0,        # 장애물 앞뒤(레이스라인 방향) 이 거리 안에서만 적용 [m]
                 kappa_max: float = 1.35,            # tan(최대 조향 0.4189) / 휠베이스 0.33 [1/m]
                 a_lat_max: float = 8.0,             # 허용 횡가속도 [m/s²]
                 a_max: float = 9.51,                # 허용 가속 [m/s²] (Gym a_max)
                 a_brake: float = 9.51,              # 허용 감속 [m/s²]
                 v_max: float = 10.0):               # 속도 보상 정규화용 [m/s]
        super().__init__()
        self.features = tuple(features)
        sc = {**DEFAULT_SCALES, **(scales or {})}
        self.register_buffer("radii", torch.as_tensor(radii, dtype=torch.float32))
        self.register_buffer("beam_angles", torch.as_tensor(beam_angles, dtype=torch.float32))
        self.register_buffer("scales", torch.tensor([sc[f] for f in self.features]))
        w = weights or {}
        self.register_buffer("w", torch.tensor([float(w.get(f, 1.0 / len(self.features))) for f in self.features]))
        self.bubble_radius, self.block_cost = bubble_radius, block_cost
        self.dyn_power, self.accel_dist = dyn_power, accel_dist
        self.kappa_mode, self.kappa_min_r, self.kappa_min_seg = kappa_mode, kappa_min_r, kappa_min_seg
        self.raceline_lat_ramp = raceline_lat_ramp
        self.near_arc_weight = near_arc_weight
        self.obstacle_depth = obstacle_depth
        self.obs_speed_w, self.obs_speed_m0, self.obs_speed_k = (obstacle_speed_weight, obstacle_speed_margin,
                                                                 obstacle_speed_per_v)
        self.collision_margin = collision_margin
        self.obs_lat_width, self.obs_lat_window = obs_lat_width, obs_lat_window
        self.kappa_max, self.a_lat_max = kappa_max, a_lat_max
        self.a_max, self.a_brake, self.v_max = a_max, a_brake, v_max

    def weights(self) -> torch.Tensor:
        return self.w

    def feature_values(self, samples: torch.Tensor, ctx: dict) -> dict:
        """항목별 값 (정규화 전), 각각 (B, K).

        samples: (B, K, n, 2)  [..., 0] = θ, [..., 1] = v
        ctx:
          v0           (B,)       현재 자차 속도
          raceline     (B, k, 3)  차 기준 레이스라인 (x, y, v)
          scan         (B, 90)    라이다 거리 (벽 + 장애물 전부)
          obstacles    (B, M, 2)  [선택] 따로 검출한 장애물 점 (차 기준)
          obstacle_mask (B, M)    [선택] 유효한 장애물 점 표시
        """
        theta, v = samples[..., 0], samples[..., 1]
        B, K, n = theta.shape
        pts = polar_to_xy(theta, self.radii)                                  # (B, K, n, 2)
        verts = torch.cat([pts.new_zeros(B, K, 1, 2), pts], dim=2)            # 원점(차) 포함 (B, K, n+1, 2)
        seg_a, seg_b = verts[:, :, :-1], verts[:, :, 1:]                      # 선분 n개
        seg = seg_b - seg_a
        seg_len = seg.norm(dim=-1).clamp_min(1e-6)                            # (B, K, n)
        out = {}

        # --- 레이스라인 추종 ---
        s_p, d_p, dist2, v_ref = project_on_raceline(pts, ctx["raceline"])   # (B, K, n)
        if self.raceline_lat_ramp > 0:
            ramp = (self.radii / self.radii[-1]) ** self.raceline_lat_ramp
            out["raceline_lat"] = (dist2 * ramp).sum(-1)
        else:
            out["raceline_lat"] = dist2.sum(-1)
        out["raceline_speed"] = ((v - v_ref) ** 2).sum(-1)

        # --- 장애물·벽 충돌: 각 선분(점 포함)이 라이다 점에 margin보다 가까우면 페널티 ---
        scan = ctx["scan"]
        lidar_xy = torch.stack([scan * torch.cos(self.beam_angles), scan * torch.sin(self.beam_angles)], -1)
        clearance = segment_point_dist(seg_a, seg_b, lidar_xy)                # (B, K, n)
        out["collision"] = F.relu(self.collision_margin - clearance).pow(2).sum(-1)
        bubble_clear = clearance
        out["obstacle_speed"] = theta.new_zeros(B, K)
        if ctx.get("obstacles") is not None and (self.obstacle_depth > 0 or self.obs_speed_w > 0):
            ob = ctx["obstacles"]
            ob = torch.where(ctx["obstacle_mask"][..., None], ob, torch.full_like(ob, 1e3))   # 무효 점은 멀리
            obs_pts = ob
            if self.obstacle_depth > 0:
                # 장애물 뒷부분: 검출 점 p 를 광선 방향으로 depth/2, depth 만큼 민 가상 점
                u = ob / ob.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                shadow = torch.cat([ob + u * self.obstacle_depth * 0.5, ob + u * self.obstacle_depth], dim=1)
                bubble_clear = torch.minimum(clearance, segment_point_dist(seg_a, seg_b, shadow))
                obs_pts = torch.cat([ob, shadow], dim=1)
            if self.obs_speed_w > 0:
                # 속도 의존 여유: 각 선분 끝 링 속도 v_i 에 비례해 장애물에서 더 멀리 (벽은 제외)
                d_obs = segment_point_dist(seg_a, seg_b, obs_pts)                          # (B, K, n)
                need = self.obs_speed_m0 + self.obs_speed_k * v
                out["obstacle_speed"] = F.relu(need - d_obs).pow(2).sum(-1)
        out["bubble"] = F.relu(self.bubble_radius - bubble_clear).pow(2).sum(-1)    # 가중합에는 안 들어감 (차단항)

        # --- 장애물 횡방향 근접: 레이스라인 좌표(s, d)로 봐서 장애물 앞뒤 window 안에 있는 점이
        #     장애물과 횡거리 width 안이면 페널티 (이전 MPPI의 lateral 페널티와 같은 방식) ---
        if ctx.get("obstacles") is not None:
            with torch.no_grad():
                s_o, d_o, _, _ = project_on_raceline(ctx["obstacles"], ctx["raceline"])  # (B, M)
            mask = ctx["obstacle_mask"].to(theta.dtype)[:, None, None]                    # (B, 1, 1, M)
            ds = s_p.unsqueeze(-1) - s_o[:, None, None]                                   # (B, K, n, M)
            dd = d_p.unsqueeze(-1) - d_o[:, None, None]
            win = F.relu(1.0 - ds.abs() / self.obs_lat_window)    # 장애물에 가까운 구간일수록 1
            over = F.relu(self.obs_lat_width - dd.abs())          # 횡으로 붙은 정도
            out["obstacle_lat"] = (win * over ** 2 * mask).sum((-1, -2))
        else:
            out["obstacle_lat"] = theta.new_zeros(B, K)

        # --- 동역학 가능성 ---
        # 선분별 곡률: 첫 선분은 차 헤딩(정면)에 접하는 원호 κ = 2 sinθ₁ / r₁,
        # 이후 선분은 연속 세 점으로 만든 원의 곡률 κ = 2·(a×b) / (|a||b||a+b|)
        k_first = 2.0 * torch.sin(theta[..., :1]) / self.radii[0]
        a, b = seg[:, :, :-1], seg[:, :, 1:]
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        k_rest = 2.0 * cross / (seg_len[..., :-1] * seg_len[..., 1:] * (a + b).norm(dim=-1).clamp_min(1e-6))
        kappa = torch.cat([k_first, k_rest], dim=-1).abs()                    # (B, K, n)
        if self.kappa_mode == "robust":
            arc = 2.0 * torch.sin(theta).abs() / self.radii                        # 헤딩 접선 원호로 각 링 점까지
            # 안쪽 링(r < kappa_min_r)은 자신이 놓인 원호 = 첫 바깥 링까지의 원호 곡률을 같이 씀
            # (짧은 간격 노이즈 없이, PP가 명령하는 가까운 링 속도에도 횡가속 제약이 걸리게)
            k_in = int((self.radii < self.kappa_min_r).sum())
            if 0 < k_in < n:
                arc = torch.cat([arc[..., k_in:k_in + 1].expand(*arc.shape[:-1], k_in), arc[..., k_in:]], dim=-1)
            long_enough = (seg_len[..., :-1] >= self.kappa_min_seg) & (seg_len[..., 1:] >= self.kappa_min_seg)
            k_seg = torch.where(long_enough, k_rest.abs(), torch.zeros_like(k_rest))
            kappa = torch.maximum(arc, F.pad(k_seg, (1, 0)))
        pw = self.dyn_power
        out["curvature"] = F.relu(kappa - self.kappa_max).pow(pw).sum(-1)
        out["lat_accel"] = F.relu(v ** 2 * kappa - self.a_lat_max).pow(pw).sum(-1)

        # 링 사이 가감속: a = (v_i² − v_{i-1}²) / (2·거리), 첫 구간은 현재 속도 v0에서 출발
        v_prev = torch.cat([ctx["v0"][:, None, None].expand(B, K, 1), v[..., :-1]], dim=-1)
        if self.accel_dist == "radial":
            dist = torch.diff(self.radii, prepend=self.radii.new_zeros(1))           # (n,) r_i − r_{i-1}
        else:
            dist = seg_len
        acc = (v ** 2 - v_prev ** 2) / (2.0 * dist)
        out["long_accel"] = (F.relu(acc - self.a_max).pow(pw) + F.relu(-acc - self.a_brake).pow(pw)).sum(-1)

        # --- 부드러움 ---
        out["smooth_theta"] = theta.diff(dim=-1).pow(2).sum(-1)
        if self.kappa_mode == "robust" and self.near_arc_weight > 0:
            # 가까운 링(r < kappa_min_r)은 헤딩에 접하고 첫 바깥 링 점을 지나는 원호 위에 있게
            k = int((self.radii < self.kappa_min_r).sum())
            if 0 < k < n:
                kap_k = 2.0 * torch.sin(theta[..., k]) / self.radii[k]                     # (B, K)
                th_arc = torch.asin((kap_k[..., None] * self.radii[:k] / 2.0).clamp(-1.0, 1.0))
                out["smooth_theta"] = out["smooth_theta"] + self.near_arc_weight * (theta[..., :k] - th_arc).pow(2).sum(-1)
        out["smooth_v"] = v.diff(dim=-1).pow(2).sum(-1)

        # --- 속도 보상: 빠를수록 cost가 내려가도록 음수 ---
        out["speed_reward"] = -v.mean(-1) / self.v_max
        return out

    def forward(self, samples: torch.Tensor, ctx: dict) -> torch.Tensor:
        """(B, K, n, 2) 샘플 → (B, K) cost."""
        f = self.feature_values(samples, ctx)
        phi = torch.stack([f[name] for name in self.features], dim=-1) / self.scales   # (B, K, F)
        cost = (phi * self.weights()).sum(-1)
        if self.obs_speed_w > 0:
            cost = cost + self.obs_speed_w * f["obstacle_speed"] / 0.01
        if self.bubble_radius > 0:
            pen = f["bubble"]
            cost = cost + torch.where(pen > 0, self.block_cost * (1.0 + pen / 0.01), torch.zeros_like(pen))
        return cost


def sample_noise(shape, generator=None, kind: str = "iid", device=None, dtype=None) -> torch.Tensor:
    """표준 정규 노이즈 (B, K, n, 2).

    iid:    링마다 독립 → 가까운 링도 크게 흔들려 지그재그 샘플이 많음
    smooth: 링 방향 누적합(random walk)을 √n으로 나눔 → i번째 링 표준편차 √((i+1)/n),
            가까운 링은 조금·먼 링은 크게 흔들리는 매끄러운 섭동 (마지막 링 표준편차 1)
    """
    z = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    if kind == "smooth":
        z = z.cumsum(dim=-2) / shape[-2] ** 0.5
    return z


def sample_and_average(mean: torch.Tensor, var: torch.Tensor, K: int, ctx: dict, cost_fn, lam: float = 1.0,
                       generator: torch.Generator | None = None, noise: str = "iid"):
    """Draw K paths per batch element, weight them by softmax(-cost / lam), return the weighted average.

    mean, var: (B, n_rings, 2) from PolarPathPolicy
    noise: "iid" | "smooth" (see sample_noise)
    returns: path (B, n_rings, 2), samples (B, K, n_rings, 2), costs (B, K), weights (B, K)
    """
    eps = sample_noise((mean.shape[0], K, *mean.shape[1:]), generator, noise, mean.device, mean.dtype)
    samples = mean.unsqueeze(1) + var.sqrt().unsqueeze(1) * eps  # reparameterised: gradients reach mean/var
    costs = cost_fn(samples, ctx)
    weights = torch.softmax(-costs / lam, dim=1)
    path = (weights[..., None, None] * samples).sum(dim=1)
    return path, samples, costs, weights
