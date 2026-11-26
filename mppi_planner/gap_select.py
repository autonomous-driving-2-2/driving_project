"""MPPI 그룹 선택 (주행 MPPI, 그리고 train.teacher_gap이면 학습 교사).

문제: 장애물 왼쪽으로 가는 샘플과 오른쪽으로 가는 샘플을 한꺼번에 가중평균하면 평균 경로가 장애물 쪽으로 간다.
방법:
  1. 라이다 90빔을 덩어리로 묶는다. 이웃 빔 거리 차가 jump(0.3 m) 넘게 튀거나, 빔이 경로 끝(마지막 링
     반지름 4.24 m)보다 멀면 끊는다. 벽 덩어리도 장애물 덩어리와 똑같이 취급.
  2. 샘플 경로마다, 각 덩어리의 모든 점에 대해 "그 점 거리 r_j에서의 경로 각도 θ(r_j)"가 점 각도 α_j보다
     크면 왼쪽(+1), 작으면 오른쪽(-1). 덩어리의 모든 점에서 같은 쪽이면 그 값, 섞이면 0(관통 → bubble이 처리).
     덩어리별 값을 이어 붙인 것이 그 경로의 그룹 (예: 장애물1 왼쪽, 장애물2 오른쪽, 왼쪽 벽 오른쪽 ...).
  3. 그룹마다 그 그룹 샘플만으로 softmax(-cost/λ) 가중평균 경로를 만든다.
  4. 그룹 평균 경로들을 같은 PathCost(bubble 포함)로 다시 평가하고, 직전에 고른 경로가 속하는 그룹에는
     hold_bonus만큼 cost를 깎아 준다 (주행 때만). cost가 가장 낮은 그룹 평균 경로로 확정.

구현: 상태 B개를 한꺼번에 텐서 연산으로 (파이썬 반복 없음, 입력과 같은 장치 = GPU면 GPU에서).
  덩어리 번호 = 끊는 지점 누적합, 그룹 = 부호 행을 사전식 정렬(안정 정렬 반복)해 같은 행끼리 번호,
  그룹 가중평균 = scatter, 그룹 재평가 = cost_fn 한 번 (빈 그룹 칸은 cost +inf).
  그룹 순서는 torch.unique와 같은 사전식.

좌표: 모두 라이다 기준 극좌표 (θ = 0 정면, + 왼쪽). θ(r)는 링 사이 선형 보간 (r < r_0 이면 θ_0).
그룹 평균 경로는 그룹 정의를 그대로 지킨다 (θ(r_j)가 θ에 선형이라 같은 쪽 값들의 평균은 같은 쪽).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def cluster_labels(scans: torch.Tensor, r_max: float, jump: float = 0.3):
    """(B, N) 빔 거리 → 덩어리 번호 (B, N) (r_max 밖 빔 = -1), 덩어리 수 (B,)."""
    valid = scans <= r_max
    B = scans.shape[0]
    prev_valid = torch.cat([valid.new_zeros(B, 1), valid[:, :-1]], 1)
    jumped = torch.cat([valid.new_ones(B, 1), (scans[:, 1:] - scans[:, :-1]).abs() > jump], 1)
    start = valid & (~prev_valid | jumped)                      # 새 덩어리 시작 빔
    lab = torch.where(valid, start.long().cumsum(1) - 1, torch.full_like(scans, -1, dtype=torch.long))
    return lab, start.sum(1)


def theta_at(theta: torch.Tensor, radii: torch.Tensor, r: torch.Tensor) -> torch.Tensor:
    """경로 θ (B, K, n) 를 상태별 반지름 r (B, N) 에서 선형 보간 → (B, K, N)."""
    B, K, n = theta.shape
    rc = r.clamp(float(radii[0]), float(radii[-1]))
    i = torch.searchsorted(radii, rc.contiguous()).clamp(1, n - 1)      # radii[i-1] <= r <= radii[i]
    r0, r1 = radii[i - 1], radii[i]
    t = ((rc - r0) / (r1 - r0)).clamp(0, 1)
    ii = i[:, None, :].expand(B, K, -1)
    th0, th1 = theta.gather(2, ii - 1), theta.gather(2, ii)
    return th0 + t[:, None] * (th1 - th0)


def signatures(theta: torch.Tensor, radii: torch.Tensor, scans: torch.Tensor, beam_angles: torch.Tensor,
               lab: torch.Tensor, n_clusters: torch.Tensor) -> torch.Tensor:
    """경로 θ (B, K, n) → (B, K, C) 덩어리별 쪽 (+1 왼쪽, -1 오른쪽, 0 관통). C = 배치 최대 덩어리 수,
    상태별로 없는 덩어리 칸은 0 (그 상태 샘플 모두 같은 값이라 그룹 나누기에 영향 없음)."""
    B, K, _ = theta.shape
    C = int(n_clusters.max()) if B else 0
    if C == 0:
        return theta.new_zeros(B, K, 0, dtype=torch.int8)
    side = theta_at(theta, radii, scans) - beam_angles                   # (B, K, N)
    M = F.one_hot(lab.clamp_min(0), C).to(theta.dtype) * (lab >= 0)[..., None]   # (B, N, C) 덩어리 소속
    size = M.sum(1)[:, None]                                             # (B, 1, C)
    n_pos = torch.einsum("bkn,bnc->bkc", (side > 0).to(theta.dtype), M)
    n_neg = torch.einsum("bkn,bnc->bkc", (side < 0).to(theta.dtype), M)
    sig = torch.where(n_pos == size, 1, torch.where(n_neg == size, -1, 0))
    exists = torch.arange(C, device=theta.device)[None] < n_clusters[:, None]
    return (sig * exists[:, None]).to(torch.int8)


def group_ids(sig: torch.Tensor):
    """부호 행 (B, K, C) → 상태별 그룹 번호 (B, K) (사전식 순서 = torch.unique(dim=0)와 같음),
    그룹 수 (B,), 그룹 대표 부호 (B, G, C)."""
    B, K, C = sig.shape
    order = torch.arange(K, device=sig.device).expand(B, K)
    for c in reversed(range(C)):                                         # 뒤 칸부터 안정 정렬 = 사전식 정렬
        key = sig[..., c].gather(1, order)
        order = order.gather(1, torch.sort(key, dim=1, stable=True).indices)
    srt = sig.gather(1, order[..., None].expand(B, K, C))
    new = torch.ones(B, K, dtype=torch.bool, device=sig.device)
    new[:, 1:] = (srt[:, 1:] != srt[:, :-1]).any(-1) if C else False
    gid_sorted = new.long().cumsum(1) - 1
    inv = torch.empty_like(gid_sorted).scatter_(1, order, gid_sorted)
    G = gid_sorted[:, -1] + 1
    rep = sig.new_zeros(B, int(G.max()), C)
    rep.scatter_(1, gid_sorted[..., None].expand(B, K, C), srt)          # 같은 그룹은 같은 행이라 덮어써도 같음
    return inv, G, rep


@torch.no_grad()
def group_means(samples: torch.Tensor, costs: torch.Tensor, scans: torch.Tensor, radii: torch.Tensor,
                beam_angles: torch.Tensor, lam: float, jump: float = 0.3):
    """samples (B, K, n, 2), costs (B, K) → 그룹별 softmax(-cost/λ) 가중평균·가중분산 (B, G, n, 2) 등."""
    B, K, n, _ = samples.shape
    lab, ncl = cluster_labels(scans, float(radii[-1]), jump)
    sig = signatures(samples[..., 0], radii, scans, beam_angles, lab, ncl)
    inv, G, rep = group_ids(sig)
    Gm = rep.shape[1]
    logits = -costs / lam
    gmax = logits.new_full((B, Gm), -torch.inf).scatter_reduce(1, inv, logits, "amax", include_self=True)
    e = torch.exp(logits - gmax.gather(1, inv))
    w = e / logits.new_zeros(B, Gm).scatter_add(1, inv, e).gather(1, inv)         # 그룹 안 softmax
    idx = inv[..., None, None].expand(B, K, n, 2)
    means = samples.new_zeros(B, Gm, n, 2).scatter_add(1, idx, w[..., None, None] * samples)
    d = samples - means.gather(1, idx)
    var = samples.new_zeros(B, Gm, n, 2).scatter_add(1, idx, w[..., None, None] * d ** 2)
    size = costs.new_zeros(B, Gm).scatter_add(1, inv, torch.ones_like(costs))
    valid = torch.arange(Gm, device=samples.device)[None] < G[:, None]           # (B, G) 실제 있는 그룹 칸
    means = torch.where(valid[..., None, None], means, means[:, :1])             # 빈 칸은 첫 그룹으로 채움 (cost 계산용)
    return {"lab": lab, "n_clusters": ncl, "sig": sig, "inv": inv, "G": G, "rep": rep, "means": means,
            "var": var, "size": size, "valid": valid}


def _group_costs(gm: dict, ctx: dict, cost_fn) -> torch.Tensor:
    gcost = cost_fn(gm["means"], ctx).clone()                                    # (B, G)
    return torch.where(gm["valid"], gcost, torch.full_like(gcost, torch.inf))


class GapSelector:
    """MPPI 샘플 → 그룹별 가중평균 → 가장 좋은 그룹 경로. 직전 선택 그룹 유지 가산점."""

    def __init__(self, radii: torch.Tensor, beam_angles, jump: float = 0.3, hold_bonus: float = 1.0):
        self.radii = radii.detach().clone().cpu()
        self.beam_angles = torch.as_tensor(beam_angles, dtype=torch.float32).cpu()
        self.jump, self.hold_bonus = jump, hold_bonus
        self.prev_theta = None
        self.last = {}
        self.n_switch = 0    # 진단: 직전 그룹이 후보에 있었는데 다른 그룹을 고른 횟수
        self.n_multi = 0     # 진단: 직전 그룹이 후보에 있던(비교가 일어난) 프레임 수

    def reset(self):
        self.prev_theta = None

    @torch.no_grad()
    def __call__(self, samples: torch.Tensor, costs: torch.Tensor, ctx: dict, cost_fn, lam: float):
        """samples (1, K, n, 2), costs (1, K) → path (1, n, 2).
        차 1대라 그룹 계산은 CPU가 빠름 (GPU는 작은 연산마다 대기) → 그룹은 CPU, 그룹 경로 재평가만 cost_fn 장치."""
        dev = samples.device
        radii, ba = self.radii, self.beam_angles
        scans = ctx["scan"][:1].cpu()
        gm = group_means(samples[:1].cpu(), costs[:1].cpu(), scans, radii, ba, lam, self.jump)
        G = int(gm["G"][0])
        gcost = cost_fn(gm["means"].to(dev), ctx)[0, :G].cpu().clone()          # (G,)
        hold = -1
        if self.prev_theta is not None and G > 1:
            psig = signatures(self.prev_theta[None, None], radii, scans, ba, gm["lab"], gm["n_clusters"])[0, 0]
            match = (gm["rep"][0, :G] == psig).all(1).nonzero()
            if match.numel():
                hold = int(match[0])
                gcost[hold] -= self.hold_bonus
        best = int(gcost.argmin())
        if hold >= 0:
            self.n_multi += 1
            self.n_switch += int(best != hold)
        means = gm["means"][0, :G]
        self.prev_theta = means[best, :, 0].clone()
        self.last = {"n_groups": G, "n_clusters": int(gm["n_clusters"][0]), "group_cost": gcost, "best": best,
                     "hold": hold, "group_size": gm["size"][0, :G].long(), "group_means": means}
        return means[best][None].to(dev)


@torch.no_grad()
def batch_group_targets(samples: torch.Tensor, costs: torch.Tensor, ctx: dict, cost_fn, lam: float,
                        radii: torch.Tensor, beam_angles, jump: float = 0.3):
    """학습 교사용 (배치): 상태마다 GapSelector와 같은 그룹 선택 (직전 그룹 가산점 없음, 상태끼리 독립).

    samples (B, K, n, 2), costs (B, K) → 고른 그룹의 가중평균 (B, n, 2), 가중분산 (B, n, 2).
    """
    dev = samples.device
    ba = torch.as_tensor(beam_angles, dtype=torch.float32).to(dev)
    gm = group_means(samples, costs, ctx["scan"], radii.to(dev), ba, lam, jump)
    best = _group_costs(gm, ctx, cost_fn).argmin(1)                              # (B,)
    pick = best[:, None, None, None].expand(-1, 1, *gm["means"].shape[2:])
    return gm["means"].gather(1, pick)[:, 0], gm["var"].gather(1, pick)[:, 0]
