"""학습용 컨트롤러 teacher: 제어 MPPI.

gym (f110_gym RaceCar) 와 같은 차량 모델로 조향·속도 명령열 K 개를 굴려 보고 cost 로 가중평균.
특권 정보 (teacher 전용): gym 참 상태 [x, y, δ, v, ψ, r, β], 조향 지연 버퍼, 지금 라이다 원시 스캔 (월드 점).

모델 (base_classes.RaceCar.update_pose 와 같음, gym 과 0.75 s 위치 소수 3 자리 일치 확인):
  조향 명령 → 지연 버퍼 2 (물리 스텝) → pid → vehicle_dynamics_st (|v| < 0.5 운동학) → RK4 (물리 dt 0.01).

v2 (팀원 C++ mppi_tracker (origin/#9_raceline_avoid_controller) 참고):
  - 롤아웃·cost 를 numba (CPU, prange) 로 — v1 torch 는 GPU 커널 호출 수에 묶여 호출당 70–175 ms
  - 명령 노이즈 AR(1) (상관 0.8), 직전 해 한 칸 밀기 (warm start), 고정 후보 (직전 해, 제동, 직전 명령 유지)
  - 하드 안전: 차 몸 원 3 개 (CoG 기준 ±0.19 m, 반경 0.185 = 0.58×0.31 직사각형 덮음) 와 라이다 점 거리 < r_hard 면 그 샘플 제외
    소프트: w_clr · relu(r_soft − d)²
  - λ 자동: λ = lam_frac · (feasible cost 중앙값 − 최소)
  - 평균 명령열을 다시 굴려 하드 위반이면 최선 샘플로
cost (스텝 합): w_track·d_path² + w_over·relu(v − v_cap)² + w_clr·relu(r_soft − d_clr)² + w_ds·Δδ² + w_dv·Δv_cmd² − w_prog·s_end
  (Δ 는 첫 스텝에서 직전에 실제로 낸 명령과의 차이부터)
"""

from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

G = 9.81
VKEYS = ("mu", "C_Sf", "C_Sr", "lf", "lr", "h", "m", "I", "s_min", "s_max", "sv_min", "sv_max",
         "v_switch", "a_max", "v_min", "v_max")


@njit(cache=True, inline="always")
def _st(x, sv, acc, p, out):
    mu, C_Sf, C_Sr, lf, lr, h, m, I = p[0], p[1], p[2], p[3], p[4], p[5], p[6], p[7]
    s_min, s_max, sv_min, sv_max, v_switch, a_max, v_min, v_max = p[8], p[9], p[10], p[11], p[12], p[13], p[14], p[15]
    d, v, psi, r, beta = x[2], x[3], x[4], x[5], x[6]
    if (d <= s_min and sv <= 0) or (d >= s_max and sv >= 0):
        sv = 0.0
    elif sv <= sv_min:
        sv = sv_min
    elif sv >= sv_max:
        sv = sv_max
    pos = a_max * v_switch / v if v > v_switch else a_max
    if (v <= v_min and acc <= 0) or (v >= v_max and acc >= 0):
        acc = 0.0
    elif acc <= -a_max:
        acc = -a_max
    elif acc >= pos:
        acc = pos
    lwb = lf + lr
    if abs(v) < 0.5:
        out[0] = v * math.cos(psi); out[1] = v * math.sin(psi); out[2] = sv; out[3] = acc
        out[4] = v / lwb * math.tan(d)
        out[5] = acc / lwb * math.tan(d) + v / (lwb * math.cos(d) ** 2) * sv
        out[6] = 0.0
    else:
        a = acc
        out[0] = v * math.cos(beta + psi); out[1] = v * math.sin(beta + psi); out[2] = sv; out[3] = acc; out[4] = r
        out[5] = (-mu * m / (v * I * lwb) * (lf ** 2 * C_Sf * (G * lr - a * h) + lr ** 2 * C_Sr * (G * lf + a * h)) * r
                  + mu * m / (I * lwb) * (lr * C_Sr * (G * lf + a * h) - lf * C_Sf * (G * lr - a * h)) * beta
                  + mu * m / (I * lwb) * lf * C_Sf * (G * lr - a * h) * d)
        out[6] = ((mu / (v ** 2 * lwb) * (C_Sr * (G * lf + a * h) * lr - C_Sf * (G * lr - a * h) * lf) - 1) * r
                  - mu / (v * lwb) * (C_Sr * (G * lf + a * h) + C_Sf * (G * lr - a * h)) * beta
                  + mu / (v * lwb) * (C_Sf * (G * lr - a * h)) * d)


@njit(cache=True)
def _phys_step(x, buf, steer_cmd, speed_cmd, dt, p, k1, k2, k3, k4, tmp):
    """gym update_pose 한 번 (RK4). buf[0] = 최신, buf[1] = 오래된 (gym 은 오래된 것을 씀)."""
    steer = buf[1]
    buf[1] = buf[0]
    buf[0] = steer_cmd
    sv_max, a_max, v_max, v_min = p[11], p[13], p[15], p[14]
    dd = steer - x[2]
    sv = (1.0 if dd > 0 else -1.0) * sv_max if abs(dd) > 1e-4 else 0.0
    vd = speed_cmd - x[3]
    if x[3] > 0.0:
        kp = 10.0 * a_max / v_max if vd > 0 else 10.0 * a_max / (-v_min)
    else:
        kp = 2.0 * a_max / v_max if vd > 0 else 2.0 * a_max / (-v_min)
    acc = kp * vd
    _st(x, sv, acc, p, k1)
    for i in range(7):
        tmp[i] = x[i] + dt / 2 * k1[i]
    _st(tmp, sv, acc, p, k2)
    for i in range(7):
        tmp[i] = x[i] + dt / 2 * k2[i]
    _st(tmp, sv, acc, p, k3)
    for i in range(7):
        tmp[i] = x[i] + dt * k3[i]
    _st(tmp, sv, acc, p, k4)
    for i in range(7):
        x[i] = x[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i])


@njit(cache=True)
def _project(px, py, P, seg_len, s_cum):
    best = 1e18; s_best = 0.0; j_best = 0
    for j in range(P.shape[0] - 1):
        dx = P[j + 1, 0] - P[j, 0]; dy = P[j + 1, 1] - P[j, 1]
        L2 = seg_len[j] * seg_len[j]
        t = ((px - P[j, 0]) * dx + (py - P[j, 1]) * dy) / L2 if L2 > 1e-12 else 0.0
        t = min(1.0, max(0.0, t))
        qx = P[j, 0] + t * dx; qy = P[j, 1] + t * dy
        d2 = (px - qx) ** 2 + (py - qy) ** 2
        if d2 < best:
            best = d2; s_best = s_cum[j] + t * seg_len[j]; j_best = j
    return math.sqrt(best), s_best, j_best


@njit(cache=True)
def _clearance(x, pts, offs, body_r):
    c = math.cos(x[4]); s = math.sin(x[4])
    dmin = 1e9
    for o in range(offs.shape[0]):
        cx = x[0] + offs[o] * c; cy = x[1] + offs[o] * s
        for i in range(pts.shape[0]):
            d = (pts[i, 0] - cx) ** 2 + (pts[i, 1] - cy) ** 2
            if d < dmin:
                dmin = d
    return math.sqrt(dmin) - body_r


@njit(cache=True)
def track_seed(x0, buf0, P, Pv, seg_len, s_cum, p, H, dt, sub, l0, lv, vscale, out):
    """추종 시드 (팀원 tracker 의 tracking seed): 경로 위 pure pursuit 로 H 스텝 굴린 명령열. out (H, 2)."""
    x = x0.copy(); buf = buf0.copy()
    k1 = np.empty(7); k2 = np.empty(7); k3 = np.empty(7); k4 = np.empty(7); tmp = np.empty(7)
    wb = p[3] + p[4]
    for t in range(H):
        d, s, j = _project(x[0], x[1], P, seg_len, s_cum)
        L = l0 + lv * max(x[3], 0.0)
        sg = min(s + L, s_cum[-1])
        jj = j
        while jj < P.shape[0] - 2 and s_cum[jj + 1] < sg:
            jj += 1
        u = (sg - s_cum[jj]) / seg_len[jj]
        u = min(1.0, max(0.0, u))
        gx = P[jj, 0] + u * (P[jj + 1, 0] - P[jj, 0]); gy = P[jj, 1] + u * (P[jj + 1, 1] - P[jj, 1])
        a = math.atan2(gy - x[1], gx - x[0]) - x[4]
        Ld = max(math.hypot(gx - x[0], gy - x[1]), 0.3)
        st = math.atan(2.0 * wb * math.sin(a) / Ld)
        st = min(p[9], max(p[8], st))
        sp = Pv[j] * vscale
        out[t, 0] = st; out[t, 1] = sp
        for _ in range(sub):
            _phys_step(x, buf, st, sp, dt, p, k1, k2, k3, k4, tmp)


@njit(cache=True, parallel=True)
def rollout_batch(x0, buf0, U, last_cmd, P, Pv, seg_len, s_cum, pts, p, w, dt, sub, offs, body_r, out_cost, out_feas, out_minclr):
    """U (K, H, 2) [조향 명령, 속도 명령]. w = [track, over, over_scale, over_add, clr, r_soft, r_hard, ds, dv, prog]."""
    K, H = U.shape[0], U.shape[1]
    for k in prange(K):
        x = x0.copy(); buf = buf0.copy()
        k1 = np.empty(7); k2 = np.empty(7); k3 = np.empty(7); k4 = np.empty(7); tmp = np.empty(7)
        cost = 0.0; feas = True; mclr = 1e9; s_end = 0.0
        ps, pv = last_cmd[0], last_cmd[1]
        for t in range(H):
            st, sp = U[k, t, 0], U[k, t, 1]
            for _ in range(sub):
                _phys_step(x, buf, st, sp, dt, p, k1, k2, k3, k4, tmp)
            d, s, j = _project(x[0], x[1], P, seg_len, s_cum)
            cost += w[0] * d * d
            vcap = Pv[j] * w[2] + w[3]
            if x[3] > vcap:
                cost += w[1] * (x[3] - vcap) ** 2
            clr = _clearance(x, pts, offs, body_r)
            if clr < mclr:
                mclr = clr
            if clr < w[5]:
                cost += w[4] * (w[5] - clr) ** 2
            if clr < w[6]:
                feas = False
            cost += w[7] * (st - ps) ** 2 + w[8] * (sp - pv) ** 2
            ps, pv = st, sp
            s_end = s
        cost -= w[9] * s_end
        out_cost[k] = cost; out_feas[k] = feas; out_minclr[k] = mclr


_CUDA_SRC = r"""
// rollout_batch (numba) 와 같은 계산의 GPU 판. 아래 double 은 precision=fp32 면 float 로 바뀜 (_GpuRollout).
#define GRAV 9.81
__device__ __forceinline__ void st_f(const double* x, double sv, double acc, const double* p, double* out) {
    double mu = p[0], C_Sf = p[1], C_Sr = p[2], lf = p[3], lr = p[4], h = p[5], m = p[6], I = p[7];
    double s_min = p[8], s_max = p[9], sv_min = p[10], sv_max = p[11], v_switch = p[12], a_max = p[13];
    double v_min = p[14], v_max = p[15];
    double d = x[2], v = x[3], psi = x[4], r = x[5], beta = x[6];
    if ((d <= s_min && sv <= 0) || (d >= s_max && sv >= 0)) sv = 0.0;
    else if (sv <= sv_min) sv = sv_min;
    else if (sv >= sv_max) sv = sv_max;
    double pos = v > v_switch ? a_max * v_switch / v : a_max;
    if ((v <= v_min && acc <= 0) || (v >= v_max && acc >= 0)) acc = 0.0;
    else if (acc <= -a_max) acc = -a_max;
    else if (acc >= pos) acc = pos;
    double lwb = lf + lr;
    if (fabs(v) < 0.5) {
        out[0] = v * cos(psi); out[1] = v * sin(psi); out[2] = sv; out[3] = acc;
        out[4] = v / lwb * tan(d);
        double cd = cos(d);
        out[5] = acc / lwb * tan(d) + v / (lwb * cd * cd) * sv;
        out[6] = 0.0;
    } else {
        double a = acc;
        out[0] = v * cos(beta + psi); out[1] = v * sin(beta + psi); out[2] = sv; out[3] = acc; out[4] = r;
        out[5] = (-mu * m / (v * I * lwb) * (lf * lf * C_Sf * (GRAV * lr - a * h) + lr * lr * C_Sr * (GRAV * lf + a * h)) * r
                  + mu * m / (I * lwb) * (lr * C_Sr * (GRAV * lf + a * h) - lf * C_Sf * (GRAV * lr - a * h)) * beta
                  + mu * m / (I * lwb) * lf * C_Sf * (GRAV * lr - a * h) * d);
        out[6] = ((mu / (v * v * lwb) * (C_Sr * (GRAV * lf + a * h) * lr - C_Sf * (GRAV * lr - a * h) * lf) - 1) * r
                  - mu / (v * lwb) * (C_Sr * (GRAV * lf + a * h) + C_Sf * (GRAV * lr - a * h)) * beta
                  + mu / (v * lwb) * (C_Sf * (GRAV * lr - a * h)) * d);
    }
}

__device__ __forceinline__ void phys_step(double* x, double* buf, double steer_cmd, double speed_cmd, double dt,
                                          const double* p) {
    double steer = buf[1];
    buf[1] = buf[0];
    buf[0] = steer_cmd;
    double sv_max = p[11], a_max = p[13], v_max = p[15], v_min = p[14];
    double dd = steer - x[2];
    double sv = fabs(dd) > 1e-4 ? (dd > 0 ? 1.0 : -1.0) * sv_max : 0.0;
    double vd = speed_cmd - x[3];
    double kp;
    if (x[3] > 0.0) kp = vd > 0 ? 10.0 * a_max / v_max : 10.0 * a_max / (-v_min);
    else kp = vd > 0 ? 2.0 * a_max / v_max : 2.0 * a_max / (-v_min);
    double acc = kp * vd;
    double k1[7], k2[7], k3[7], k4[7], tmp[7];
    st_f(x, sv, acc, p, k1);
    for (int i = 0; i < 7; i++) tmp[i] = x[i] + dt / 2 * k1[i];
    st_f(tmp, sv, acc, p, k2);
    for (int i = 0; i < 7; i++) tmp[i] = x[i] + dt / 2 * k2[i];
    st_f(tmp, sv, acc, p, k3);
    for (int i = 0; i < 7; i++) tmp[i] = x[i] + dt * k3[i];
    st_f(tmp, sv, acc, p, k4);
    for (int i = 0; i < 7; i++) x[i] = x[i] + dt / 6 * (k1[i] + 2 * k2[i] + 2 * k3[i] + k4[i]);
}

extern "C" __global__ void rollout(const double* x0, const double* buf0, const double* U, const double* last,
                                   const double* P, const double* Pv, const double* seg_len, const double* s_cum, int M,
                                   const double* pts, int N, const double* p, const double* w, const double* offs,
                                   int n_offs, const double* scal, int sub, int K, int H, double* out) {
    double body_r = scal[0], dt = scal[1];
    // 스레드 LANES 개 = 샘플 하나 (LANES = 1, 2, 4, …, 32). 물리·투영은 LANES 스레드가 같은 값을 똑같이 계산하고,
    // 라이다 점 거리 최솟값만 나눠 계산한 뒤 warp 안에서 min (순서 무관이라 CPU 와 같은 값).
    extern __shared__ double sp_pts[];                     // 라이다 점 (N, 2) 블록 공유
    for (int i = threadIdx.x; i < 2 * N; i += blockDim.x) sp_pts[i] = pts[i];
    __syncthreads();
    int lane = threadIdx.x % LANES;
    int k = (blockIdx.x * blockDim.x + threadIdx.x) / LANES;
    if (k >= K) return;
    double x[7], buf[2];
    for (int i = 0; i < 7; i++) x[i] = x0[i];
    buf[0] = buf0[0]; buf[1] = buf0[1];
    double cost = 0.0, mclr = 1e9, s_end = 0.0;
    bool feas = true;
    double ps = last[0], pv = last[1];
    for (int t = 0; t < H; t++) {
        double st = U[(k * H + t) * 2], spd = U[(k * H + t) * 2 + 1];
        for (int q = 0; q < sub; q++) phys_step(x, buf, st, spd, dt, p);
        // 경로 투영
        double best = 1e18, s_best = 0.0; int j_best = 0;
        for (int j = 0; j < M - 1; j++) {
            double dx = P[2 * (j + 1)] - P[2 * j], dy = P[2 * (j + 1) + 1] - P[2 * j + 1];
            double L2 = seg_len[j] * seg_len[j];
            double tt = L2 > 1e-12 ? ((x[0] - P[2 * j]) * dx + (x[1] - P[2 * j + 1]) * dy) / L2 : 0.0;
            tt = fmin(1.0, fmax(0.0, tt));
            double qx = P[2 * j] + tt * dx, qy = P[2 * j + 1] + tt * dy;
            double d2 = (x[0] - qx) * (x[0] - qx) + (x[1] - qy) * (x[1] - qy);
            if (d2 < best) { best = d2; s_best = s_cum[j] + tt * seg_len[j]; j_best = j; }
        }
        double d = sqrt(best);
        cost += w[0] * d * d;
        double vcap = Pv[j_best] * w[2] + w[3];
        if (x[3] > vcap) cost += w[1] * (x[3] - vcap) * (x[3] - vcap);
        // 차 몸 원과 라이다 점 거리
        double c = cos(x[4]), s = sin(x[4]);
        double dmin = 1e9;
        for (int o = 0; o < n_offs; o++) {
            double cx = x[0] + offs[o] * c, cy = x[1] + offs[o] * s;
            for (int i = lane; i < N; i += LANES) {
                double ex = sp_pts[2 * i] - cx, ey = sp_pts[2 * i + 1] - cy;
                double dd2 = ex * ex + ey * ey;
                if (dd2 < dmin) dmin = dd2;
            }
        }
        for (int sh = LANES / 2; sh > 0; sh >>= 1) dmin = fmin(dmin, __shfl_xor_sync(0xffffffff, dmin, sh, LANES));
        double clr = sqrt(dmin) - body_r;
        if (clr < mclr) mclr = clr;
        if (clr < w[5]) cost += w[4] * (w[5] - clr) * (w[5] - clr);
        if (clr < w[6]) feas = false;
        cost += w[7] * (st - ps) * (st - ps) + w[8] * (spd - pv) * (spd - pv);
        ps = st; pv = spd;
        s_end = s_best;
    }
    cost -= w[9] * s_end;
    if (lane == 0) { out[k] = cost; out[K + k] = mclr; out[2 * K + k] = feas ? 1.0 : 0.0; }
}
"""


class _GpuRollout:
    """rollout_batch 의 GPU 판 (torch NVRTC 로 CUDA 커널 컴파일). 입력은 한 번에 올리고 결과도 한 번에 내림."""

    BLOCK = 128

    def __init__(self, p, w, offs, body_r, lanes=1, precision="fp64"):
        import re
        import torch
        self.torch = torch
        self.lanes = int(lanes)
        src = _CUDA_SRC
        if precision == "fp32":                  # float 판: 자료형 float + 실수 상수에 f (double 연산이 섞이지 않게)
            src = re.sub(r"\bdouble\b", "float", src)
            src = re.sub(r"(?<![\w.])(\d+\.\d*(?:e-?\d+)?|\d+e-?\d+)(?![\w.])", r"\1f", src)
        else:
            assert precision == "fp64", precision
        self.np_dt, self.t_dt = (np.float32, torch.float32) if precision == "fp32" else (np.float64, torch.float64)
        self.fn = torch.cuda._compile_kernel(f"#define LANES {self.lanes}\n" + src, "rollout")
        dev = torch.device("cuda")
        self.p = torch.as_tensor(p, dtype=self.t_dt, device=dev)
        self.w = torch.as_tensor(w, dtype=self.t_dt, device=dev)
        self.offs = torch.as_tensor(offs, dtype=self.t_dt, device=dev)
        self.body_r = float(body_r)

    def __call__(self, x0, b0, U, last, P, Pv, seg_len, s_cum, pts, dt, sub, out_cost, out_feas, out_minclr):
        torch = self.torch
        K, H = U.shape[0], U.shape[1]
        M, N = P.shape[0], pts.shape[0]
        parts = [x0, b0, last, P.reshape(-1), Pv, seg_len, s_cum, pts.reshape(-1), U.reshape(-1), np.array([self.body_r, dt])]
        sizes = [a.size for a in parts]
        host = torch.from_numpy(np.concatenate([np.asarray(a, self.np_dt).reshape(-1) for a in parts])).pin_memory()
        dbuf = host.to("cuda", non_blocking=True)
        v = list(torch.split(dbuf, sizes))
        x0d, b0d, lastd, Pd, Pvd, sld, scd, ptsd, Ud, scald = v
        out = torch.empty(3 * K, dtype=self.t_dt, device="cuda")
        self.fn(grid=((self.lanes * K + self.BLOCK - 1) // self.BLOCK, 1, 1), block=(self.BLOCK, 1, 1),
                args=[x0d, b0d, Ud, lastd, Pd, Pvd, sld, scd, int(M), ptsd, int(N), self.p, self.w, self.offs,
                      int(self.offs.numel()), scald, int(sub), int(K), int(H), out],
                shared_mem=int(2 * N * np.dtype(self.np_dt).itemsize))
        o = out.cpu().numpy().astype(np.float64)
        out_cost[:] = o[:K]; out_minclr[:] = o[K:2 * K]; out_feas[:] = o[2 * K:] > 0.5


class CtrlTeacher:
    """제어 MPPI (numba). act(state, buf, wp_world, scan_xy_world, init_cmd) → (steer, speed).
    device="cuda" 면 K 개 샘플 롤아웃만 GPU 커널 (_GpuRollout), 나머지 (노이즈, 시드, 평균 검증) 는 같은 CPU 코드."""

    def __init__(self, veh: dict, device=None, K=512, H=32, dt_c=0.025, sub=2, iters=1, lam_frac=0.1,
                 sig_steer=0.06, sig_speed=1.0, rho=0.8, w_track=20.0, w_prog=8.0, w_over=2.0, over_scale=1.2,
                 over_add=0.5, w_clr=200.0, r_soft=0.25, r_hard=0.05, w_ds=200.0, w_dv=0.5, body_r=0.185,
                 v_max_cmd=14.0, seed=0, threads=None, seed_blend=0.2, seed_l0=0.6, seed_lv=0.2,
                 seed_vscales=(1.0, 0.85, 0.7), gpu_lanes=1, gpu_precision="fp64"):
        self.p = np.array([float(veh[k]) for k in VKEYS])
        self.K, self.H, self.dt_c, self.sub, self.iters, self.lam_frac = K, H, dt_c, sub, iters, lam_frac
        self.sig = np.array([sig_steer, sig_speed]); self.rho = rho
        self.w = np.array([w_track, w_over, over_scale, over_add, w_clr, r_soft, r_hard, w_ds, w_dv, w_prog], dtype=np.float64)
        self.offs = np.array([-0.19, 0.0, 0.19]); self.body_r = body_r
        self.s_lim = (float(veh["s_min"]), float(veh["s_max"])); self.v_max_cmd = v_max_cmd
        self.rng = np.random.default_rng(seed)
        self.seed_blend, self.seed_l0, self.seed_lv = seed_blend, seed_l0, seed_lv
        self.seed_vscales = tuple(float(v) for v in (seed_vscales if hasattr(seed_vscales, "__len__") else [seed_vscales]))
        if threads:
            import numba
            numba.set_num_threads(int(threads))
        self.gpu = (_GpuRollout(self.p, self.w, self.offs, self.body_r, gpu_lanes, gpu_precision)
                    if str(device or "cpu").startswith("cuda") else None)
        self.reset()
        self.stats = {"calls": 0, "nofeas": 0, "mean_bad": 0}

    def reset(self):
        self.U = None

    def _noise(self, K, H):
        e = self.rng.standard_normal((K, H, 2)) * self.sig
        z = np.empty_like(e)
        z[:, 0] = e[:, 0]
        s = math.sqrt(1 - self.rho ** 2)
        for t in range(1, H):
            z[:, t] = self.rho * z[:, t - 1] + s * e[:, t]
        return z

    def act(self, state, buf, wp, scan_xy, init_cmd=None):
        x0 = np.asarray(state, dtype=np.float64)
        b0 = np.asarray(buf, dtype=np.float64)
        P = np.ascontiguousarray(np.asarray(wp[:, :2], dtype=np.float64)); Pv = np.asarray(wp[:, 2], dtype=np.float64)
        seg_len = np.maximum(np.hypot(*(P[1:] - P[:-1]).T), 1e-6); s_cum = np.r_[0.0, np.cumsum(seg_len)]
        pts = np.asarray(scan_xy, dtype=np.float64)
        if pts.shape[0] == 0:
            pts = np.array([[1e4, 1e4]])
        last = np.asarray(init_cmd if init_cmd is not None else (x0[2], x0[3]), dtype=np.float64)
        dt = self.dt_c / self.sub
        K, H = self.K, self.H
        seeds = []
        for vs in self.seed_vscales:                                         # 추종 시드 (경로 PP 롤아웃)
            o = np.empty((H, 2))
            track_seed(x0, b0, P, Pv, seg_len, s_cum, self.p, H, dt, self.sub, self.seed_l0, self.seed_lv, vs, o)
            seeds.append(o)
        if self.U is None:
            self.U = seeds[0].copy()
        else:
            self.U = np.concatenate([self.U[1:], self.U[-1:]], 0)            # 한 칸 밀기 (warm start)
            self.U = (1 - self.seed_blend) * self.U + self.seed_blend * seeds[0]   # 팀원 tracker: 0.8 old + 0.2 seed
        self.stats["calls"] += 1
        for _ in range(self.iters):
            U = self.U[None] + self._noise(K, H)
            U[0] = self.U                                                    # 직전 해
            U[1] = np.tile(last, (H, 1))                                     # 직전 명령 유지
            U[2] = self.U; U[2, :, 1] = 0.0                                  # 제동 (조향은 직전 해)
            U[3] = np.tile(last, (H, 1)); U[3, :, 1] = 0.0                   # 제동 + 조향 유지
            for i, sd in enumerate(seeds):
                U[4 + i] = sd                                                # 추종 시드들
            U[..., 0] = np.clip(U[..., 0], *self.s_lim)
            U[..., 1] = np.clip(U[..., 1], 0.0, self.v_max_cmd)
            cost = np.empty(K); feas = np.empty(K, dtype=np.bool_); mclr = np.empty(K)
            if self.gpu is not None:
                self.gpu(x0, b0, U, last, P, Pv, seg_len, s_cum, pts, dt, self.sub, cost, feas, mclr)
            else:
                rollout_batch(x0, b0, U, last, P, Pv, seg_len, s_cum, pts, self.p, self.w, dt, self.sub, self.offs,
                              self.body_r, cost, feas, mclr)
            if not feas.any():
                self.stats["nofeas"] += 1
                best = int(np.argmax(mclr))                                  # 여유를 가장 많이 남기는 샘플
                self.U = U[best].copy()
                continue
            c = np.where(feas, cost, np.inf)
            cmin = c.min()
            lam = max(1e-3, self.lam_frac * (np.median(c[feas]) - cmin))
            wts = np.where(feas, np.exp(-(c - cmin) / lam), 0.0)
            wts /= wts.sum()
            mean = (wts[:, None, None] * U).sum(0)
            # 평균 명령열 검증
            c1 = np.empty(1); f1 = np.empty(1, dtype=np.bool_); m1 = np.empty(1)
            rollout_batch(x0, b0, mean[None], last, P, Pv, seg_len, s_cum, pts, self.p, self.w, dt, self.sub,
                          self.offs, self.body_r, c1, f1, m1)
            if f1[0]:
                self.U = mean
            else:
                self.stats["mean_bad"] += 1
                self.U = U[int(np.argmin(c))].copy()
        return float(self.U[0, 0]), float(self.U[0, 1])
