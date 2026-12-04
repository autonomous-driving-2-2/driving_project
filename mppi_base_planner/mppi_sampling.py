"""MPPI over polar-ring paths: sample K paths from the policy's Gaussian, score them, weighted-average."""

import torch
import torch.nn as nn
import torch.nn.functional as F

# 비용 항목 이름 (PathCost.features 순서와 동일)
FEATURES = (
    "raceline_lat",   # 레이스라인 추종: 각 점과 레이스라인 사이 횡거리²
    "raceline_speed", # 레이스라인 추종: 각 점의 v와 레이스라인 v 차이²
    "collision",      # 장애물·벽: 경로 선분이 라이다 점에서 margin 안으로 들어온 양²
    "curvature",      # 동역학: 곡률이 최소 회전반경 한계를 넘은 양²
    "lat_accel",      # 동역학: 횡가속도 v²κ가 한계를 넘은 양²
    "long_accel",     # 동역학: 링 사이 속도 변화에 필요한 가감속이 한계를 넘은 양²
    "smooth_theta",   # 부드러움: 인접 링 사이 Δθ²
    "smooth_v",       # 부드러움: 인접 링 사이 Δv²
    "speed_reward",   # 속도 보상: 평균 속도가 빠를수록 cost 감소 (음수 값)
)

# 각 항목을 대략 같은 크기로 맞추는 고정 스케일 (값 / scale). 학습되는 건 가중치뿐이고 이건 단위 정규화용.
DEFAULT_SCALES = {
    "raceline_lat": 0.25, "raceline_speed": 4.0, "collision": 0.01,
    "curvature": 1.0, "lat_accel": 4.0, "long_accel": 4.0,
    "smooth_theta": 0.05, "smooth_v": 1.0, "speed_reward": 1.0,
}


def polar_to_xy(theta: torch.Tensor, radii: torch.Tensor) -> torch.Tensor:
    """링 위 각도 θ(라이다처럼 차 기준, 정면 0, 왼쪽 +)를 차 기준 (x, y)로 변환.

    theta: (..., n), radii: (n,) -> (..., n, 2)
    """
    return torch.stack([radii * torch.cos(theta), radii * torch.sin(theta)], dim=-1)


def kappa_to_theta(kappa: torch.Tensor, radii: torch.Tensor, sub: int = 16, extend: float = 0.6) -> torch.Tensor:
    """구간 곡률 → 링 극좌표 각도. kappa (..., n) → theta (..., n).

    차(라이다 원점)에서 헤딩 0으로 출발해 구간 i (호 길이 r_i − r_{i−1}, r_0 = 0) 동안 곡률 κ_i 원호로 진행.
    마지막 구간 뒤로 extend·r_n 만큼 κ_n 으로 더 이어 (휘어서 반경이 덜 늘어나도 마지막 링에 닿게),
    헤딩은 ±π/2 로 제한하고, 그래도 못 닿으면 끝 헤딩으로 직선 2·r_n 연장.
    적분 곡선이 반경 r_i 를 처음 지나는 점의 각도가 θ_i. 노이즈를 κ 에 주면 샘플 경로가 매끄러운 원호들이 된다.
    """
    shp = kappa.shape
    k = kappa.reshape(-1, shp[-1])                                           # (M, n)
    seg = torch.diff(radii, prepend=radii.new_zeros(1))                     # (n,)
    seg = torch.cat([seg, (extend * radii[-1]).reshape(1)])                  # (n+1,)
    k = torch.cat([k, k[:, -1:]], -1)                                        # (M, n+1)
    ds = (seg / sub).repeat_interleave(sub)                                  # (G,)
    kk = k.repeat_interleave(sub, dim=-1)                                    # (M, G)
    dpsi = kk * ds
    # 헤딩을 ±π/2 로 제한 (링 극좌표가 표현하는 범위 = 앞쪽 반평면). 한쪽으로만 꺾는 경로는 반경이 단조 증가 → 링마다 교차 한 번
    psi_end = dpsi.cumsum(-1).clamp(-torch.pi / 2, torch.pi / 2)
    psi_mid = 0.5 * (psi_end + torch.cat([psi_end.new_zeros(psi_end.shape[0], 1), psi_end[:, :-1]], -1))
    x = torch.cat([k.new_zeros(k.shape[0], 1), (ds * torch.cos(psi_mid)).cumsum(-1)], -1)   # (M, G+1)
    y = torch.cat([k.new_zeros(k.shape[0], 1), (ds * torch.sin(psi_mid)).cumsum(-1)], -1)
    # 휘어 말려서 바깥 링에 못 닿는 경로: 끝에서 마지막 헤딩으로 직선 2·r_n 연장 (모든 링에 교차점이 생기게)
    L = 2.0 * radii[-1] * torch.linspace(1.0 / 32, 1.0, 32, device=k.device, dtype=k.dtype)   # (32,)
    x = torch.cat([x, x[:, -1:] + L * torch.cos(psi_end[:, -1:])], -1)
    y = torch.cat([y, y[:, -1:] + L * torch.sin(psi_end[:, -1:])], -1)
    rho = torch.sqrt(x * x + y * y)
    hit = rho[:, None, :] >= radii[None, :, None]                           # (M, n, G+1)
    j = hit.float().argmax(-1).clamp_min(1)                                  # 처음 r_i 이상인 점 (없으면 0 → 1)
    none = ~hit.any(-1)
    j = torch.where(none, torch.full_like(j, rho.shape[-1] - 1), j)
    r0, r1 = rho.gather(1, j - 1), rho.gather(1, j)
    t = ((radii[None] - r0) / (r1 - r0).clamp_min(1e-9)).clamp(0.0, 1.0)
    px = x.gather(1, j - 1) + t * (x.gather(1, j) - x.gather(1, j - 1))
    py = y.gather(1, j - 1) + t * (y.gather(1, j) - y.gather(1, j - 1))
    return torch.atan2(py, px).reshape(shp)


def project_on_raceline(points: torch.Tensor, raceline: torch.Tensor):
    """점들을 차 앞쪽 레이스라인 조각(k개 점을 이은 꺾은선)에 수직으로 내려서 (s, d) 좌표를 구한다.

    좌표계: 모두 "차 기준" = 라이다 좌표계 (원점 = 라이다 위치, +x = 차 정면, +y = 차 왼쪽, 단위 m).

    입력
      points   (B, ..., 2)  투영할 점들의 (x, y). B = 배치(동시에 계산하는 차 상태 수).
                            가운데 "..." 은 아무 모양이나 됨. 호출하는 곳은 두 군데:
                              - 경로 점:   (B, K, n, 2)  K = MPPI 샘플 경로 수, n = 링 수(경로 점 수)
                              - 장애물 점: (B, M, 2)     M = 라이다로 검출한 장애물 점 최대 개수
      raceline (B, k, 3)    차 앞쪽 레이스라인 k개 점 (x, y, v). 관측의 "rl" 그대로
                            (environment.World.observe: 차 위치를 레이스라인에 투영한 s0에서
                             -0.5 m부터 0.5 m 간격으로 k=16개, 즉 차 뒤 0.5 m ~ 앞 7 m).
                            v = 그 점의 레이스라인 목표 속도 [m/s].
                            이웃한 두 점을 이은 선분 k-1개가 레이스라인 꺾은선이다.

    반환 (모두 points에서 마지막 2를 뺀 모양 (B, ...)):
      s     — 레이스라인 첫 점(raceline[:, 0])부터 투영점까지 꺾은선을 따라 잰 거리 [m] (진행 방향 좌표)
      d     — 가장 가까운 선분에서 잰 부호 있는 횡거리 [m] (진행 방향 기준 왼쪽 +, 오른쪽 -)
      dist2 — 가장 가까운 선분까지의 거리² [m²] (선분 끝을 넘어가면 끝점까지 거리라 d²와 다를 수 있음)
      v_ref — 투영점에서 선분 양 끝 속도를 선형 보간한 레이스라인 속도 [m/s]
    """
    batch, mid_shape = points.shape[0], points.shape[1:-1]       # mid_shape = 위의 "..." 부분
    # 점 차원을 하나로 펴고(P = "..."의 원소 수), 선분 차원과 브로드캐스트되도록 축 하나 추가
    pt = points.reshape(batch, -1, 1, 2)                                         # (B, P, 1, 2)
    seg_start_xy = raceline[:, :-1, :2].unsqueeze(1)                             # (B, 1, k-1, 2) 선분 시작점 A
    seg_vec = (raceline[:, 1:, :2] - raceline[:, :-1, :2]).unsqueeze(1)          # (B, 1, k-1, 2) 선분 벡터 A→B
    seg_len2 = (seg_vec ** 2).sum(-1).clamp_min(1e-9)                            # (B, 1, k-1) 선분 길이²
    start_to_pt = pt - seg_start_xy                                              # (B, P, k-1, 2) 벡터 A→점

    # 점을 각 선분 위로 내린 위치 t (0 = A, 1 = B). 선분 밖으로 나가면 끝점으로 자름
    t_on_seg = ((start_to_pt * seg_vec).sum(-1) / seg_len2).clamp(0.0, 1.0)      # (B, P, k-1)
    # 점과 선분 위 가장 가까운 점 (A + t·AB) 사이 거리², 모든 선분에 대해
    dist2_each_seg = ((start_to_pt - t_on_seg.unsqueeze(-1) * seg_vec) ** 2).sum(-1)  # (B, P, k-1)
    nearest_seg = dist2_each_seg.argmin(-1, keepdim=True)                       # (B, P, 1) 가장 가까운 선분 번호 (미분 대상 아님)

    # 부호 있는 횡거리 = (AB × A→점) / |AB|  (2D 외적: 점이 AB 왼쪽이면 +)
    cross = seg_vec[..., 0] * start_to_pt[..., 1] - seg_vec[..., 1] * start_to_pt[..., 0]
    d = (cross / seg_len2.sqrt()).gather(-1, nearest_seg).squeeze(-1)           # (B, P)
    dist2 = dist2_each_seg.gather(-1, nearest_seg).squeeze(-1)                  # (B, P)
    t_near = t_on_seg.gather(-1, nearest_seg).squeeze(-1)                       # (B, P) 가장 가까운 선분 위 위치

    nearest_seg = nearest_seg.squeeze(-1)                                       # (B, P)
    seg_len = seg_len2.squeeze(1).sqrt()                                        # (B, k-1) 선분 길이
    seg_start_s = F.pad(seg_len.cumsum(-1), (1, 0))[:, :-1]                     # (B, k-1) 각 선분 시작점까지의 누적 거리
    s = seg_start_s.gather(-1, nearest_seg) + t_near * seg_len.gather(-1, nearest_seg)
    v_start = raceline[:, :-1, 2].gather(-1, nearest_seg)                       # 선분 시작점 속도
    v_end = raceline[:, 1:, 2].gather(-1, nearest_seg)                          # 선분 끝점 속도
    v_ref = v_start + t_near * (v_end - v_start)
    return tuple(z.reshape(batch, *mid_shape) for z in (s, d, dist2, v_ref))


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
                 collision_v_ref: float = 0.0,       # >0: 속도 곱 collision
                                                     #   collision_i = (collision_a + (v_i / v_ref)²) · relu(여유 − d_i)²
                                                     #   가까워도 느리면 페널티가 작음 → 장애물(라이다 점) 근처에서 그 구간 감속 유도
                                                     #   0 = 예전처럼 속도와 무관 relu(여유 − d_i)²
                 collision_a: float = 0.2,           #   속도 곱 collision의 기본 배수 (정지해도 너무 붙는 건 약하게 막음)
                 lat_accel_gamma: float = 1.0,       # lat_accel 링별 할인 γ^i (i = 0..n-1)
                 raceline_speed_scale: float = 1.0,     # raceline_speed 목표 = 레이스라인 속도 × 이 배율 (2026-11-29)
                 raceline_speed_mode: str = "sym",     # sym = (v − v_ref)² (기존), below = relu(v_ref − v)² (느릴 때만)
                 path_param: str = "theta",         # 첫 채널: "theta" = 링 각도, "kappa" = 구간 곡률 (kappa_to_theta 로 변환)
                 temporal_weight: float = 0.0,       # >0: 직전 스텝 경로와의 옆 변위² 벌 (경로가 스텝마다 왔다갔다 하는 것 억제)
                 speed_reward_mask: int = -1,        # >=0: collision 여유(margin) 안에 든 링은 speed_reward 에서 뺌, 앞뒤 이 개수 링까지 같이 (-1 = 끔)
                                                     #   ctx["prev_theta"], ctx["prev_mask"] 가 있을 때만 (prev_path_theta 참고)
                                                     #   먼 링은 다음 스텝에 다시 계획 → 덜 믿음. 1.0 = 예전과 같음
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
        self.collision_margin = collision_margin
        self.collision_v_ref, self.collision_a = collision_v_ref, collision_a
        self.lat_accel_gamma = lat_accel_gamma
        self.raceline_speed_mode = raceline_speed_mode
        self.raceline_speed_scale = raceline_speed_scale
        self.temporal_weight = temporal_weight
        self.speed_reward_mask = speed_reward_mask
        self.path_param = path_param
        self.kappa_max, self.a_lat_max = kappa_max, a_lat_max
        self.a_max, self.a_brake, self.v_max = a_max, a_brake, v_max

    def weights(self) -> torch.Tensor:
        return self.w

    def to_theta(self, samples: torch.Tensor) -> torch.Tensor:
        """(..., n, 2) 출력 → (θ, v). path_param = kappa 면 곡률을 적분해 링 각도로."""
        if self.path_param != "kappa":
            return samples
        return torch.stack([kappa_to_theta(samples[..., 0], self.radii), samples[..., 1]], -1)

    def feature_values(self, samples: torch.Tensor, ctx: dict) -> dict:
        """항목별 값 (정규화 전), 각각 (B, K).

        samples: (B, K, n, 2)  [..., 0] = θ, [..., 1] = v
        ctx:
          v0           (B,)       현재 자차 속도
          raceline     (B, k, 3)  차 기준 레이스라인 (x, y, v)
          scan         (B, 90)    라이다 거리 (벽 + 장애물 전부)
        path_param = kappa 면 [..., 0] = 구간 곡률 → 먼저 θ 로 변환
        """
        samples = self.to_theta(samples)
        theta, v = samples[..., 0], samples[..., 1]
        B, K, n = theta.shape
        pts = polar_to_xy(theta, self.radii)                                  # (B, K, n, 2)
        verts = torch.cat([pts.new_zeros(B, K, 1, 2), pts], dim=2)            # 원점(차) 포함 (B, K, n+1, 2)
        seg_a, seg_b = verts[:, :, :-1], verts[:, :, 1:]                      # 선분 n개
        seg = seg_b - seg_a
        seg_len = seg.norm(dim=-1).clamp_min(1e-6)                            # (B, K, n)
        out = {}

        # --- 레이스라인 추종 ---
        _, _, dist2, v_ref = project_on_raceline(pts, ctx["raceline"])       # (B, K, n)
        if self.raceline_lat_ramp > 0:
            ramp = (self.radii / self.radii[-1]) ** self.raceline_lat_ramp
            out["raceline_lat"] = (dist2 * ramp).sum(-1)
        else:
            out["raceline_lat"] = dist2.sum(-1)
        v_tgt = self.raceline_speed_scale * v_ref                          # 목표 속도 = 레이스라인 속도 × 배율 (기본 1)
        if self.raceline_speed_mode == "below":
            out["raceline_speed"] = F.relu(v_tgt - v).pow(2).sum(-1)       # 목표보다 느릴 때만 벌 (빠른 건 벌 없음)
        else:
            out["raceline_speed"] = ((v - v_tgt) ** 2).sum(-1)

        # --- 장애물·벽 충돌: 각 선분(점 포함)이 라이다 점에 margin보다 가까우면 페널티 ---
        scan = ctx["scan"]
        lidar_xy = torch.stack([scan * torch.cos(self.beam_angles), scan * torch.sin(self.beam_angles)], -1)
        clearance = segment_point_dist(seg_a, seg_b, lidar_xy)                # (B, K, n)
        near = F.relu(self.collision_margin - clearance).pow(2)               # (B, K, n) 선분 i (링 i-1 → i)
        if self.collision_v_ref > 0:
            near = (self.collision_a + (v / self.collision_v_ref) ** 2) * near   # v_i = 선분 끝 링 목표 속도
        out["collision"] = near.sum(-1)
        out["bubble"] = F.relu(self.bubble_radius - clearance).pow(2).sum(-1)       # 가중합에는 안 들어감 (차단항)

        # --- 동역학 가능성 ---
        # 선분별 곡률: 첫 선분은 차 헤딩(정면)에 접하는 원호 κ = 2 sinθ₁ / r₁,
        # 이후 선분은 연속 세 점으로 만든 원의 곡률 κ = 2·(a×b) / (|a||b||a+b|)
        k_first = 2.0 * torch.sin(theta[..., :1]) / self.radii[0]
        a, b = seg[:, :, :-1], seg[:, :, 1:]
        cross = a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]
        k_rest = 2.0 * cross / (seg_len[..., :-1] * seg_len[..., 1:] * (a + b).norm(dim=-1).clamp_min(1e-6))
        kappa = torch.cat([k_first, k_rest], dim=-1).abs()                    # (B, K, n)
        if self.kappa_mode == "robust":
            # 현재 차에서 목표점까지의 곡률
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
        lat = F.relu(v ** 2 * kappa - self.a_lat_max).pow(pw)                # (B, K, n)
        if self.lat_accel_gamma != 1.0:
            lat = lat * self.lat_accel_gamma ** torch.arange(n, device=lat.device, dtype=lat.dtype)
        out["lat_accel"] = lat.sum(-1)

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
        if self.speed_reward_mask >= 0:
            # 선분 i (링 i-1 → i) 가 벽·장애물 margin 안이면 그 끝 링 v_i 는 속도 보상 없음 (앞뒤 pad 링까지)
            hit = (clearance < self.collision_margin).float()                     # (B, K, n)
            pad = int(self.speed_reward_mask)
            if pad > 0:
                hit = F.max_pool1d(hit.reshape(-1, 1, n), 2 * pad + 1, stride=1, padding=pad).reshape(B, K, n)
            out["speed_reward"] = -(v * (1.0 - hit)).sum(-1) / n / self.v_max
        else:
            out["speed_reward"] = -v.mean(-1) / self.v_max
        return out

    def forward(self, samples: torch.Tensor, ctx: dict) -> torch.Tensor:
        """(B, K, n, 2) 샘플 → (B, K) cost."""
        f = self.feature_values(samples, ctx)
        phi = torch.stack([f[name] for name in self.features], dim=-1) / self.scales   # (B, K, F)
        cost = (phi * self.weights()).sum(-1)
        if self.bubble_radius > 0:
            pen = f["bubble"]
            cost = cost + torch.where(pen > 0, self.block_cost * (1.0 + pen / 0.01), torch.zeros_like(pen))
        if self.temporal_weight > 0 and "prev_theta" in ctx:
            # 링 반경에서의 옆 변위 r_i·(θ_i − θ̂_i) [m] 제곱합, 직전 경로가 덮는 링만
            lat = (self.to_theta(samples)[..., 0] - ctx["prev_theta"][:, None]) * self.radii
            cost = cost + self.temporal_weight * (ctx["prev_mask"][:, None] * lat.pow(2)).sum(-1)
        return cost


def prev_path_theta(prev_xy_world: torch.Tensor, laser_pose, radii: torch.Tensor):
    """직전 스텝 경로(월드 좌표 (n, 2))를 지금 라이다 기준으로 옮겨, 링 반경 r_i 마다 그 경로의 각도 θ̂_i.

    경로 점들을 반경 순으로 보고 r_i 를 끼는 두 점 사이에서 각도를 선형 보간.
    반환 theta (n,), mask (n,) (r_i 가 옮긴 경로의 반경 범위 밖이면 0).
    """
    x, y, yaw = (float(v) for v in laser_pose)
    c, s = torch.cos(torch.tensor(-yaw)), torch.sin(torch.tensor(-yaw))
    d = prev_xy_world - torch.tensor([x, y], dtype=prev_xy_world.dtype)
    loc = torch.stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]], -1)
    rho = loc.norm(dim=-1)
    ang = torch.atan2(loc[:, 1], loc[:, 0])
    theta = torch.zeros_like(radii)
    mask = torch.zeros_like(radii)
    for i, r in enumerate(radii.tolist()):
        for j in range(len(rho) - 1):
            r0, r1 = float(rho[j]), float(rho[j + 1])
            if r0 - 1e-4 <= r <= r1 + 1e-4 and r1 > r0:
                t = (r - r0) / (r1 - r0)
                theta[i] = ang[j] + t * (ang[j + 1] - ang[j])
                mask[i] = 1.0
                break
    return theta, mask


_BSPLINE_NOISE = {}


def bspline_noise_basis(n: int, m: int, device=None, dtype=None) -> torch.Tensor:
    """(n, m) 링 θ 노이즈 = 기저 @ 제어점 z (z = 정규 m 개의 누적합 / √m, 랜덤워크).
    3차 clamped B-spline (노트 = 링 번호 균일). 행마다 크기를 smooth 노이즈와 같은 √((i+1)/n) 로 맞춤
    → 링별 표준편차는 smooth 와 같고 모양만 매끄러움 (Δθ² 0.90 → m5 0.23, Δ²θ² 1.59 → 0.045)."""
    key = (n, m, str(device), dtype)
    if key not in _BSPLINE_NOISE:
        import numpy as np
        from bspline import _clamped_knots, _design
        u = np.arange(n, dtype=np.float64)
        deg = min(3, m - 1)
        A = _design(_clamped_knots(u, m, deg), deg, u)
        L = np.tril(np.ones((m, m))) / np.sqrt(m)                       # 랜덤워크: z = L ε
        A = A @ L
        A = A / np.sqrt((A ** 2).sum(1, keepdims=True)) * np.sqrt((np.arange(n) + 1) / n)[:, None]
        _BSPLINE_NOISE[key] = torch.tensor(A, dtype=dtype or torch.float32, device=device)
    return _BSPLINE_NOISE[key]


def sample_noise(shape, generator=None, kind: str = "iid", device=None, dtype=None) -> torch.Tensor:
    """표준 정규 노이즈 (B, K, n, 2).

    iid:    링마다 독립 → 가까운 링도 크게 흔들려 지그재그 샘플이 많음
    smooth: 링 방향 누적합(random walk)을 √n으로 나눔 → i번째 링 표준편차 √((i+1)/n),
            가까운 링은 조금·먼 링은 크게 흔들리는 매끄러운 섭동 (마지막 링 표준편차 1)
    smooth_vshift: θ 는 smooth 그대로, 속도 v 만 (샘플마다 전 링 공통 이동 + smooth)/√2 ·√2 꼴
            v_i 표준편차 √(0.5 + 0.5·(i+1)/n) → 링1 ≈ 0.74 (smooth 는 0.32): PP 가 명령하는 가까운 링 속도도 탐색
    """
    if kind.startswith("mixbsv"):
        # mixbsv{m}_vshift: 절반 smooth_vshift, 절반 bsv{m} (θ·v 모두 B-spline)
        K = shape[-3]; h = K // 2
        a = sample_noise((*shape[:-3], h, *shape[-2:]), generator, "smooth_vshift", device, dtype)
        b = sample_noise((*shape[:-3], K - h, *shape[-2:]), generator, "bsv" + kind[len("mixbsv"):], device, dtype)
        return torch.cat([a, b], dim=-3)
    if kind.startswith("mixbs"):
        # mixbs{m}_vshift: 샘플 절반 smooth_vshift (국소 회피용 랜덤워크), 절반 bspline{m}_vshift (매끄러운 모양). K 축 = shape[-3]
        # mixbs{m}q{pct}_vshift (2026-12-01): B-spline 비율 pct% (예: mixbs5q75_vshift = 75 % B-spline)
        K = shape[-3]
        spec = kind[len("mixbs"):].split("_")[0]
        frac = int(spec.split("q")[1]) / 100 if "q" in spec else 0.5
        kind = "mixbs" + spec.split("q")[0] + "_vshift"
        h = K - int(round(K * frac))
        a = sample_noise((*shape[:-3], h, *shape[-2:]), generator, "smooth_vshift", device, dtype)
        b = sample_noise((*shape[:-3], K - h, *shape[-2:]), generator, "bspline" + kind[len("mixbs"):], device, dtype)
        return torch.cat([a, b], dim=-3)
    if kind.startswith("bsv"):
        # bsv{m}_vshift (2026-12-01): θ·v 둘 다 B-spline 제어점 m 개 (v 는 + 전 링 공통 이동), 속도 프로파일도 매끄럽게 탐색
        m = int(kind[len("bsv"):].split("_")[0])
        n = shape[-2]
        Bm = bspline_noise_basis(n, m, device=device, dtype=dtype)
        zt = torch.randn((*shape[:-2], m), generator=generator, device=device, dtype=dtype) @ Bm.T
        zv = torch.randn((*shape[:-2], m), generator=generator, device=device, dtype=dtype) @ Bm.T
        shift = torch.randn((*shape[:-2], 1), generator=generator, device=device, dtype=dtype)
        return torch.stack([zt, (shift + zv) * 0.5 ** 0.5], dim=-1)
    if kind.startswith("bspline"):
        # bspline{m}_vshift (2026-11-30): θ 노이즈만 B-spline 제어점 m 개에서 (평균 경로는 그대로, 노이즈 모양만 매끄럽게),
        # v 는 smooth_vshift 와 같음
        m = int(kind[len("bspline"):].split("_")[0])
        n = shape[-2]
        zc = torch.randn((*shape[:-2], m), generator=generator, device=device, dtype=dtype)
        zt = zc @ bspline_noise_basis(n, m, device=zc.device, dtype=zc.dtype).T                # (..., n)
        zv = torch.randn((*shape[:-2], n), generator=generator, device=device, dtype=dtype).cumsum(-1) / n ** 0.5
        shift = torch.randn((*shape[:-2], 1), generator=generator, device=device, dtype=dtype)
        return torch.stack([zt, (shift + zv) * 0.5 ** 0.5], dim=-1)
    z = torch.randn(shape, generator=generator, device=device, dtype=dtype)
    if kind == "kiid_vshift":
        # 곡률 출력용: κ 는 구간마다 독립 (적분하면 매끄러운 경로), 속도는 smooth_vshift 와 같음
        zv = z[..., 1].cumsum(dim=-1) / shape[-2] ** 0.5
        shift = torch.randn((*shape[:-2], 1), generator=generator, device=device, dtype=dtype)
        return torch.stack([z[..., 0], (shift + zv) * 0.5 ** 0.5], dim=-1)
    if kind in ("smooth", "smooth_vshift"):
        z = z.cumsum(dim=-2) / shape[-2] ** 0.5
    if kind == "smooth_vshift":
        shift = torch.randn((*shape[:-2], 1), generator=generator, device=device, dtype=dtype)   # (B, K, 1)
        z = torch.stack([z[..., 0], (shift + z[..., 1]) * 0.5 ** 0.5], dim=-1)
    return z


def sample_and_average(mean: torch.Tensor, var: torch.Tensor, K: int, ctx: dict, cost_fn, lam: float = 1.0,
                       generator: torch.Generator | None = None, noise: str = "iid", smoother=None, extra=None):
    """Draw K paths per batch element, weight them by softmax(-cost / lam), return the weighted average.

    mean, var: (B, n_rings, 2) from PolarPathPolicy
    noise: "iid" | "smooth" (see sample_noise)
    returns: path (B, n_rings, 2), samples (B, K, n_rings, 2), costs (B, K), weights (B, K)
    """
    eps = sample_noise((mean.shape[0], K, *mean.shape[1:]), generator, noise, mean.device, mean.dtype)
    samples = mean.unsqueeze(1) + var.sqrt().unsqueeze(1) * eps  # reparameterised: gradients reach mean/var
    if smoother is not None:
        samples = smoother(samples)      # bspline.BSplineSmoother: 비용 계산 전에 샘플마다 B-spline 맞춤 (링 값)
    if extra is not None:
        samples = torch.cat([samples, extra.to(samples.dtype)], 1)   # Biased-MPPI: 보조 후보 경로 (B, A, n, 2) 를 같은 cost 로
    costs = cost_fn(samples, ctx)
    weights = torch.softmax(-costs / lam, dim=1)
    path = (weights[..., None, None] * samples).sum(dim=1)
    return path, samples, costs, weights
