# PPO update adapted from CleanRL ppo_continuous_action.py
#   https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo_continuous_action.py
#   docs: https://docs.cleanrl.dev/rl-algorithms/ppo/#ppo_continuous_actionpy
#
# MIT License
#
# Copyright (c) 2019 CleanRL developers
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.
#
# 바꾼 점 (CleanRL 원본 대비):
#   - Agent: 64-64 tanh MLP 대신 student 구조 (student.StudentNet: 라이다 1D CNN + IMU/명령/경로 MLP).
#     critic 도 같은 구조 + 특권 입력 (속도, 조향 상태, yaw rate, 슬립, 횡오차) — asymmetric actor-critic.
#     actor_logstd 는 원본처럼 상태 무관 학습 파라미터 (처음 값 --init-std).
#   - 롤아웃: gym 벡터 env 대신 rollout.py --ppo-record 병렬 작업 (ROS 타이밍 흉내 시뮬) 이 저장한 npz 를 한 번에 읽음.
#     한 번 실행 = 원본의 iteration 1 회 (롤아웃 → GAE → update_epochs × minibatch).
#   - 보상 (env 쪽, --reward path 기본): 플래너 경로 진행 − w_lat·경로 횡오차² − w_slow·[v < v_slow] − w_ds·Δ조향²
#     − crash (충돌·멈춤 재시작). --reward raceline = 예전 레이스라인 Δs 진행. 원본 NormalizeReward 와 같은 방식으로
#     할인 수익 표준편차로 나눔 (RunningMeanStd 상태는 critic 체크포인트에 저장해 반복 간 유지).
#     격자 지도 보상 항목 (선택, 기본 0): w_trk·추종 오차², w_marg·차체 여유 부족², w_slip·미끄럼², w_stop·[정지]
#     (#14_rl_controller 에서 추가, mppi_base_planner/grid_reward.py).
#   - 사전학습 (DAgger) actor 에서 시작하므로 원본 loss 에 BC 항 bc_coef·‖μ − μ_ref‖² 추가 (bc_coef=0 이면 원본과 같음),
#     actor / critic 학습률 분리, 학습률 annealing 없음.
#   - 하이퍼파라미터: 원본과 다른 것 = actor lr 3e-5 (원본 3e-4), update_epochs 4 (원본 10), target_kl 0.02 (원본 없음).
#     원본과 같은 것 = γ 0.99, λ 0.95, clip 0.2, minibatch 32, vf_coef 0.5, ent_coef 0, max_grad_norm 0.5, Adam eps 1e-5.
#   - 그대로 둔 것: GAE, clipped surrogate loss, value clipping, advantage 정규화, approx_kl 계산, gradient norm clip.
"""
python ppo_cleanrl.py --data 'runs/<TAG>/it3/*.npz' --actor runs/<TAG>/a3.pt --ref runs/<TAG>/a0.pt \
    --critic runs/<TAG>/critic.pt --out runs/<TAG>/a4.pt
"""

import argparse
import dataclasses
import glob
import os
import time
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.normal import Normal

from student import StudentNet


# Args 클래스는 김민호 담당 (CleanRL 하이퍼파라미터 기반, w_trk ~ v_stop 은 최영진 #14)
@dataclass
class Args:
    data: str = ""
    """npz glob (rollout.py --ppo-record 출력)"""
    actor: str = ""
    """현재 actor 체크포인트"""
    ref: str = ""
    """BC 기준 actor (처음 DAgger student)"""
    critic: str = ""
    """critic 체크포인트 (없으면 새로 만듦)"""
    out: str = ""
    """갱신된 actor 저장 경로"""
    seed: int = 1
    cuda: bool = True
    critic_only: bool = False
    """critic 예열만 (첫 반복)"""

    # Algorithm specific arguments (CleanRL 기본값, 사전학습 actor 미세조정에 맞게 lr·epochs 만 조정)
    learning_rate: float = 3e-5
    """actor 학습률"""
    critic_learning_rate: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    num_minibatches: int = 32
    update_epochs: int = 4
    norm_adv: bool = True
    clip_coef: float = 0.2
    clip_vloss: bool = True
    ent_coef: float = 0.0
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    target_kl: float = 0.02
    norm_reward: bool = True
    init_std: tuple = (0.05, 0.03)
    """처음 탐색 σ (정규화 조향, 속도) — actor 체크포인트에 logstd 없을 때"""
    bc_coef: float = 1.0
    # 보상
    reward: str = "path"
    """path = 플래너 경로 기준 (진행·횡오차·저속), raceline = 예전 (레이스라인 Δs)"""
    crash: float = 20.0
    w_ds: float = 2.0
    w_lat: float = 20.0
    """플래너 경로 횡오차² 벌점 가중치 [1/m²]. 경로가 50 ms 마다 차 위치에서 새로 나와 횡오차가 작음
    (PPO 수집 데이터: 평균 0.02 m, 상위 5% 0.05 m) → 20 이면 0.05 m 에서 틱당 0.05 (진행 ≈ 0.15/틱의 1/3)"""
    v_slow: float = 1.5
    """이 속도 [m/s] 밑이면 매 틱 w_slow 벌점"""
    w_slow: float = 0.2
    # 격자 지도 보상 (rollout.py --grid-reward 로 기록한 경우만, mppi_base_planner/grid_reward.py)
    w_trk: float = 0.0
    """플래너 경로 횡추종 오차² 벌점 (플래너 경로가 격자 기준 안전할 때만)"""
    w_marg: float = 0.0
    """차체 여유가 marg0 미만일 때 (marg0 - 여유)² 벌점"""
    marg0: float = 0.10
    w_slip: float = 0.0
    """차체 미끄럼각 |β| 가 slip0 를 넘으면 (|β| - slip0)² 벌점 (급제동·미끄러짐 방지)"""
    slip0: float = 0.3
    w_stop: float = 0.0
    """속도 v_stop 미만 틱마다 벌점 (정지 교착 방지)"""
    v_stop: float = 0.5


# parse_args 함수는 김민호 담당
def parse_args() -> Args:
    ap = argparse.ArgumentParser()
    for f in dataclasses.fields(Args):
        flag = "--" + f.name.replace("_", "-")
        if f.type in (bool, "bool"):
            ap.add_argument(flag, type=lambda x: x.lower() in ("1", "true", "yes"), default=f.default)
        elif f.type in (tuple, "tuple"):
            ap.add_argument(flag, type=float, nargs="+", default=f.default)
        else:
            ap.add_argument(flag, type=type(f.default), default=f.default)
    return Args(**vars(ap.parse_args()))


# RunningMeanStd 클래스는 김민호 담당 (gymnasium RunningMeanStd 와 같은 계산)
class RunningMeanStd:
    """gymnasium.wrappers.normalize.RunningMeanStd 와 같음 (NormalizeReward 가 쓰는 것)."""

    # __init__ 함수는 김민호 담당
    def __init__(self, epsilon=1e-4):
        self.mean, self.var, self.count = 0.0, 1.0, epsilon

    # update 함수는 김민호 담당
    def update(self, x):
        bm, bv, bc = float(np.mean(x)), float(np.var(x)), len(x)
        delta, tot = bm - self.mean, self.count + bc
        new_mean = self.mean + delta * bc / tot
        m2 = self.var * self.count + bv * bc + delta ** 2 * self.count * bc / tot
        self.mean, self.var, self.count = new_mean, m2 / tot, tot


# layer_init 함수는 김민호 담당 (CleanRL 원본 그대로)
def layer_init(layer, std=np.sqrt(2), bias_const=0.0):
    torch.nn.init.orthogonal_(layer.weight, std)
    torch.nn.init.constant_(layer.bias, bias_const)
    return layer


# Agent 클래스는 김민호 담당 (CleanRL Agent 를 student 구조로 바꿈)
class Agent(nn.Module):
    # __init__ 함수는 김민호 담당
    def __init__(self, n_vec, n_priv, hid=128, n_act=2):
        super().__init__()
        self.critic = StudentNet(n_vec=n_vec + n_priv, hid=hid, n_out=1)
        layer_init(self.critic.head[-1], std=1.0)
        self.actor_mean = StudentNet(n_vec=n_vec, hid=hid, n_out=n_act)
        self.actor_logstd = nn.Parameter(torch.zeros(1, n_act))

    # get_value 함수는 김민호 담당
    def get_value(self, scan, cvec):
        return self.critic(scan, cvec)

    # get_action_and_value 함수는 김민호 담당
    def get_action_and_value(self, scan, vec, cvec, action=None):
        action_mean = self.actor_mean(scan, vec)
        action_logstd = self.actor_logstd.expand_as(action_mean)
        action_std = torch.exp(action_logstd)
        probs = Normal(action_mean, action_std)
        if action is None:
            action = probs.sample()
        return action, probs.log_prob(action).sum(1), probs.entropy().sum(1), self.critic(scan, cvec), action_mean


PRIV_SCALE = (10.0, 0.4, 3.0, 0.3, 1.0)     # 특권 입력 정규화 (속도, 조향, yaw rate, 슬립, 횡오차)


# load_rollout 함수는 김민호 담당 (격자·미끄럼·정지 보상 항목은 최영진 #14)
def load_rollout(files, args):
    """npz 파일들 → 펼친 텐서 + 파일별 경계. 보상 (틱마다):
    path    : 플래너 경로 진행 − w_lat·경로 횡오차² − w_slow·[v < v_slow] − w_ds·Δ조향² − crash·[충돌·멈춤]
              진행 = 이번 틱 → 다음 틱 차 이동을 이번 틱 경로 접선에 투영한 길이 [m]
    raceline: 레이스라인 Δs − w_ds·Δ조향² − crash·[충돌·멈춤] (예전)"""
    D = [np.load(f) for f in files]
    if args.reward == "path":
        assert all("pinfo" in d for d in D), "reward=path 는 pinfo 가 기록된 npz 필요 (새 rollout.py --ppo-record)"
    rew, dones, stats = [], [], {"crash": 0, "ticks": 0, "prog": 0.0, "lat2": 0.0, "slow": 0}
    for d in D:
        s, done, L, A = d["s"], d["done"], float(d["L"]), d["act"]
        n = len(s)
        ds = np.zeros(n)
        if args.reward == "path":
            pi = d["pinfo"].astype(np.float64)                      # [x, y, v, 횡오차, tx, ty]
            ds[:-1] = ((pi[1:, :2] - pi[:-1, :2]) * pi[:-1, 4:6]).sum(1)
        else:
            ds[:-1] = (s[1:] - s[:-1] + L / 2) % L - L / 2
        ds[done > 0] = 0.0                                          # 끝난 틱 다음은 재배치 위치라 진행 없음
        ds = np.clip(ds, -1.0, 1.0)
        dst = np.zeros(n)
        dst[1:] = A[1:, 0] - A[:-1, 0]
        dst[1:][done[:-1] > 0] = 0.0
        r = ds - args.w_ds * dst ** 2
        if args.reward == "path":
            slow = pi[:, 2] < args.v_slow
            r -= args.w_lat * pi[:, 3] ** 2 + args.w_slow * slow
            stats["lat2"] += float((pi[:, 3] ** 2).sum()); stats["slow"] += int(slow.sum())
        if "trk" in d.files and (args.w_trk > 0 or args.w_marg > 0):
            trk, marg, valid = d["trk"], d["marg"], d["valid"].astype(np.float64)
            r = r - args.w_trk * valid * np.minimum(trk, 1.0) ** 2
            r = r - args.w_marg * np.maximum(0.0, args.marg0 - marg) ** 2
            stats["trk"] = stats.get("trk", 0.0) + float(trk.sum())
            stats["lowm"] = stats.get("lowm", 0) + int((marg < args.marg0).sum())
            stats["valid"] = stats.get("valid", 0.0) + float(valid.sum())
        if args.w_slip > 0:
            r = r - args.w_slip * np.maximum(0.0, np.abs(d["priv"][:, 3]) - args.slip0) ** 2
        if args.w_stop > 0:
            stop = d["priv"][:, 0] < args.v_stop
            r = r - args.w_stop * stop
            stats["stop"] = stats.get("stop", 0) + int(stop.sum())
        r[done == 1] -= args.crash
        # CleanRL 규약: dones[t] = obs[t] 가 새 에피소드 첫 관측 (직전 전이에서 끝남)
        dn = np.zeros(n, np.float32)
        dn[1:] = done[:-1] > 0
        rew.append(r.astype(np.float32)); dones.append(dn)
        stats["crash"] += int((done == 1).sum()); stats["ticks"] += n; stats["prog"] += float(ds.sum())
    cat = lambda k: np.concatenate([d[k] for d in D])
    lens = [len(d["s"]) for d in D]
    return (cat("scan"), cat("vec"), cat("priv"), cat("act"), cat("logp"), np.concatenate(rew), np.concatenate(dones),
            np.concatenate([[d["done"][-1] > 0] for d in D]), lens, stats)


# 메인 (PPO 업데이트) 은 김민호 담당 (CleanRL 업데이트 루프 기반, 격자 통계 출력은 최영진 #14)
if __name__ == "__main__":
    args = parse_args()
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and args.cuda else "cpu")

    files = sorted(glob.glob(args.data))
    obs_scan, obs_vec, priv, actions, logprobs, rewards, dones, last_done, lens, st = load_rollout(files, args)
    N = len(rewards)
    print(f"files {len(files)} ticks {N} crashes {st['crash']} ({st['crash'] / max(N, 1) * 4000:.2f}/100 s) "
          f"progress {st['prog'] / max(N, 1) * 40:.2f} m/s ({args.reward}) "
          f"lat_rms {np.sqrt(st['lat2'] / max(N, 1)):.3f} m slow {st['slow'] / max(N, 1) * 100:.1f}%", flush=True)
    if "stop" in st:
        print(f"slow(<{args.v_stop} m/s) ticks {st['stop'] / N * 100:.2f}%", flush=True)
    if "trk" in st:
        print(f"grid: track err {st['trk'] / N:.3f} m  margin<{args.marg0} {st['lowm'] / N * 100:.1f}%  "
              f"planner path valid {st['valid'] / N * 100:.1f}%", flush=True)

    # agent: actor 는 student 체크포인트, critic 은 이어서 학습
    ck = torch.load(args.actor, map_location="cpu", weights_only=False)
    kw = ck.get("net_kw", {})
    agent = Agent(obs_vec.shape[1], priv.shape[1], hid=kw.get("hid", 128))
    agent.actor_mean.load_state_dict(ck["model"])
    logstd0 = ck.get("logstd", np.log(np.asarray(args.init_std, np.float32)))
    agent.actor_logstd.data[:] = torch.as_tensor(np.asarray(logstd0, np.float32)).reshape(1, -1)
    rms = RunningMeanStd()
    if os.path.exists(args.critic):
        cc = torch.load(args.critic, map_location="cpu", weights_only=False)
        agent.critic.load_state_dict(cc["model"])
        if "rms" in cc:
            rms.mean, rms.var, rms.count = cc["rms"]
    ref = StudentNet(**torch.load(args.ref, map_location="cpu", weights_only=False).get("net_kw", {}))
    ref.load_state_dict(torch.load(args.ref, map_location="cpu", weights_only=False)["model"])
    agent, ref = agent.to(device), ref.to(device).eval()

    # NormalizeReward (CleanRL make_env 의 wrapper 와 같은 계산: 할인 수익의 표준편차로 나눔, 그리고 ±10 clip)
    if args.norm_reward:
        ret, rets = 0.0, np.zeros(N)
        for t in range(N):
            if dones[t]:
                ret = 0.0
            ret = ret * args.gamma + rewards[t]
            rets[t] = ret
        rms.update(rets)
        rewards = np.clip(rewards / np.sqrt(rms.var + 1e-8), -10, 10).astype(np.float32)

    T = lambda x: torch.as_tensor(x).to(device)
    obs_scan, obs_vec, actions, logprobs, rewards, dones = map(T, (obs_scan, obs_vec, actions, logprobs, rewards, dones))
    cvec = torch.cat([obs_vec, T(priv) / torch.tensor(PRIV_SCALE, device=device)], 1)

    optimizer = optim.Adam([{"params": agent.actor_mean.parameters(), "lr": args.learning_rate},
                            {"params": [agent.actor_logstd], "lr": args.learning_rate},
                            {"params": agent.critic.parameters(), "lr": args.critic_learning_rate}], eps=1e-5)

    with torch.no_grad():
        values = torch.cat([agent.get_value(obs_scan[i:i + 4096], cvec[i:i + 4096])[:, 0] for i in range(0, N, 4096)])
        mu_ref = torch.cat([ref(obs_scan[i:i + 4096], obs_vec[i:i + 4096]) for i in range(0, N, 4096)])
        # bootstrap value if not done — 파일 (= 병렬 env 한 개의 롤아웃) 마다 따로, 원본 GAE 그대로
        # (GPU 원소 접근이 느려 numpy 로 같은 계산)
        v_np, r_np, d_np = values.cpu().numpy(), rewards.cpu().numpy(), dones.cpu().numpy()
        adv_np = np.zeros(N, np.float32)
        o = 0
        for fi, n in enumerate(lens):
            next_done = 1.0                                # 파일 끝 = 잘림 (원본처럼 done 으로 취급, bootstrap 없음)
            next_value = 0.0
            lastgaelam = 0
            for t in reversed(range(n)):
                if t == n - 1:
                    nextnonterminal = 1.0 - next_done
                    nextvalues = next_value
                else:
                    nextnonterminal = 1.0 - d_np[o + t + 1]
                    nextvalues = v_np[o + t + 1]
                delta = r_np[o + t] + args.gamma * nextvalues * nextnonterminal - v_np[o + t]
                adv_np[o + t] = lastgaelam = delta + args.gamma * args.gae_lambda * nextnonterminal * lastgaelam
            o += n
        advantages = torch.as_tensor(adv_np, device=device)
        returns = advantages + values

    b_logprobs, b_actions, b_advantages, b_returns, b_values = logprobs, actions, advantages, returns, values
    batch_size = N
    minibatch_size = batch_size // args.num_minibatches
    update_epochs = args.update_epochs * (3 if args.critic_only else 1)

    # Optimizing the policy and value network
    t0 = time.time()
    b_inds = np.arange(batch_size)
    clipfracs = []
    for epoch in range(update_epochs):
        np.random.shuffle(b_inds)
        stat = np.zeros(5); nb = 0
        for start in range(0, batch_size - minibatch_size + 1, minibatch_size):
            end = start + minibatch_size
            mb_inds = torch.as_tensor(b_inds[start:end], device=device)

            _, newlogprob, entropy, newvalue, mean = agent.get_action_and_value(
                obs_scan[mb_inds], obs_vec[mb_inds], cvec[mb_inds], b_actions[mb_inds])
            logratio = newlogprob - b_logprobs[mb_inds]
            ratio = logratio.exp()

            with torch.no_grad():
                # calculate approx_kl http://joschu.net/blog/kl-approx.html
                old_approx_kl = (-logratio).mean()
                approx_kl = ((ratio - 1) - logratio).mean()
                clipfracs += [((ratio - 1.0).abs() > args.clip_coef).float().mean().item()]

            mb_advantages = b_advantages[mb_inds]
            if args.norm_adv:
                mb_advantages = (mb_advantages - mb_advantages.mean()) / (mb_advantages.std() + 1e-8)

            # Policy loss
            pg_loss1 = -mb_advantages * ratio
            pg_loss2 = -mb_advantages * torch.clamp(ratio, 1 - args.clip_coef, 1 + args.clip_coef)
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            # Value loss
            newvalue = newvalue.view(-1)
            if args.clip_vloss:
                v_loss_unclipped = (newvalue - b_returns[mb_inds]) ** 2
                v_clipped = b_values[mb_inds] + torch.clamp(
                    newvalue - b_values[mb_inds],
                    -args.clip_coef,
                    args.clip_coef,
                )
                v_loss_clipped = (v_clipped - b_returns[mb_inds]) ** 2
                v_loss_max = torch.max(v_loss_unclipped, v_loss_clipped)
                v_loss = 0.5 * v_loss_max.mean()
            else:
                v_loss = 0.5 * ((newvalue - b_returns[mb_inds]) ** 2).mean()

            entropy_loss = entropy.mean()
            bc_loss = ((mean - mu_ref[mb_inds]) ** 2).sum(-1).mean()        # 추가: 사전학습 actor 근처 유지
            if args.critic_only:
                loss = v_loss * args.vf_coef
            else:
                loss = pg_loss - args.ent_coef * entropy_loss + v_loss * args.vf_coef + args.bc_coef * bc_loss

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(agent.parameters(), args.max_grad_norm)
            optimizer.step()
            stat += [float(v_loss.detach()), float(pg_loss.detach()), float(bc_loss.detach()), float(approx_kl), float(entropy_loss.detach())]; nb += 1

        stat /= max(nb, 1)
        print(f"ep {epoch + 1} v_loss {stat[0]:.4f} pg {stat[1]:+.4f} bc {stat[2]:.5f} approx_kl {stat[3]:.4f} "
              f"clipfrac {np.mean(clipfracs):.3f} std {torch.exp(agent.actor_logstd).detach().cpu().numpy().round(4).tolist()}", flush=True)
        if not args.critic_only and args.target_kl is not None and approx_kl > args.target_kl:
            print(f"early stop (approx_kl {float(approx_kl):.4f} > {args.target_kl})", flush=True)
            break

    y_pred, y_true = b_values.cpu().numpy(), b_returns.cpu().numpy()
    var_y = np.var(y_true)
    explained_var = np.nan if var_y == 0 else 1 - np.var(y_true - y_pred) / var_y
    print(f"explained_variance {explained_var:.3f}  {time.time() - t0:.0f}s", flush=True)

    agent = agent.cpu()
    torch.save({"model": agent.critic.state_dict(), "net_kw": {"n_vec": cvec.shape[1], "hid": kw.get("hid", 128), "n_out": 1},
                "rms": (rms.mean, rms.var, rms.count)}, args.critic)
    torch.save({"model": agent.actor_mean.state_dict(), "net_kw": kw,
                "logstd": agent.actor_logstd.detach().numpy().reshape(-1)}, args.out)
