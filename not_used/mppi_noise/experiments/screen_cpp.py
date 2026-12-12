"""Isolated MPPI + compiled team C++ PP screening; not official ROS scoring.

The professor's F1TENTH physics and obstacle generator are imported unchanged.
Physics=100 Hz, path planning=20 Hz, compiled C++ PP=40 Hz (2/3-frame ticks).
GT pose/local motion match the repository's documented diagnostic launch. There
is no ROS transport/sensor noise here and first contact ends this stricter test.
"""
import argparse
import ctypes
import hashlib
import inspect
import json
import math
import random
import shutil
import sys
import time
from collections import Counter,deque
from pathlib import Path

import gymnasium as gym
import numpy as np
import rclpy
import torch
import yaml
from f110_gym.envs.base_classes import RaceCar
from f1tenth_gym_ros.map_selection import map_yaml_stem
from race_manager.obstacle_spawner import ObstacleManager
from std_msgs.msg import Int32

REPO=Path(__file__).resolve().parents[2]
HERE=REPO/'mppi_noise/runs/screen'
MAIN=REPO/'mppi_planner'
MAP=None
MODEL=MAIN/'checkpoint.pt'
CONFIG=MAIN/'config.yaml'
sys.path.insert(0,str(REPO))
sys.path.insert(0,str(MAIN))
from planner import load
import mppi_sampling
from native_controller import NativePP,waypoints

ORIGINAL_NOISE=mppi_sampling.sample_noise
STACK=Path('/home/misys/forza_ws/race_stack')


class Course:
    def __init__(self,root):
        self.root=root
        root.mkdir(parents=True,exist_ok=True)
        assets=HERE/'assets/stack_master/maps/berlin'
        assets.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(MAP,assets,dirs_exist_ok=True)
        self.assets=assets
        raw=json.loads((assets/'global_waypoints.json').read_text())['global_traj_wpnts_iqp']['wpnts']
        self.xy=np.array([[w['x_m'],w['y_m']] for w in raw]);self.s=np.array([w['s_m'] for w in raw]);self.yaw=np.array([w['psi_rad'] for w in raw])
        self.length=float(self.s[-1]+np.linalg.norm(self.xy[-1]-self.xy[0]))
        params=yaml.safe_load((STACK/'stack_master/config/SIM/sim_params.yaml').read_text())
        self.env=gym.make('f110_gym:f110-v1',map=map_yaml_stem(str(assets/'berlin_orig.yaml')),map_ext='.png',params=params,num_agents=1,disable_env_checker=True)
        config=yaml.safe_load((STACK/'utilities/nodes/race_manager/config/race_manager_params.yaml').read_text())['obstacle_spawner']['ros__parameters']
        config.update(waypoints_file=str(assets/'global_waypoints.json'),seed=2026,num_obstacles=9)
        path=root/'spawner.yaml';path.write_text(yaml.safe_dump({'obstacle_spawner':{'ros__parameters':config}}))
        rclpy.init(args=['--ros-args','--params-file',str(path)])
        self.spawner=ObstacleManager()
        from rclpy.logging import LoggingSeverity
        self.spawner.get_logger().set_level(LoggingSeverity.WARN)

    def place(self, lap=None):
        if lap is None:
            self.spawner.place()
        else:
            self.spawner.lap_callback(Int32(data=lap))
        layout=[(x.x,x.y,x.theta,.3,.3) for x in self.spawner.current]
        RaceCar.static_obstacles=list(layout)
        return layout

    def reset(self,seed,count):
        self.spawner.rng=random.Random(seed);self.spawner.num_obstacles=count
        self.spawner.lap=0
        self.layout=self.place()
        self.env.unwrapped.sim.agents[0].seed=200007+seed
        i=5
        self.obs,_,_,_=self.env.reset(poses=np.array([[*self.xy[i],self.yaw[i]]]))
        self.previous=float(self.s[i]);self.progress=0.

    def pose(self):
        o=self.obs
        return np.array([o['poses_x'][0],o['poses_y'][0],o['poses_theta'][0]])

    def advance(self,command):
        self.obs,_,_,_=self.env.step(np.array([[command[1],command[0]]]))
        pose=self.pose();j=int(np.argmin(((self.xy-pose[:2])**2).sum(1)))
        now=float(self.s[j]);self.progress+=(now-self.previous+self.length/2)%self.length-self.length/2;self.previous=now
        return j,self.env.unwrapped.sim.agents[0].collision_kind

    def close(self):
        self.spawner.destroy_node();rclpy.shutdown();self.env.close()


def run(c,world,planner,config,seed,count,laps,max_sim,root):
    case=f"{config['method']}_K{config['K']}_fc{config['cutoff']}_p{config['basis']}_g{int(config['gap'])}_s{seed}_o{count}_l{laps}_{config['profile']}"
    if config['method']=='reference':case+='forward_v2'
    dest=root/(case+'.json')
    binary=HERE/('native/libteam_pp.so' if config['profile']=='main' else 'native/libteam_pp_readme.so')
    pp_params=HERE/('native/stack_master/config/NUC2/l1_params.yaml' if config['profile']=='main' else 'native/readme_l1_params.yaml')
    fingerprint_files=[Path(__file__),Path(__file__).with_name('native_controller.py'),Path(__file__).with_name('native_pp.cpp'),MODEL,CONFIG,binary,pp_params,*MAIN.glob('*.py'),*(MAIN.parent/'mppi_noise').glob('*.py')]
    fingerprint_files.extend(sorted(MAP.glob('*')))
    fingerprint_files.extend([Path(inspect.getsourcefile(RaceCar)),Path(inspect.getsourcefile(ObstacleManager)),
                              STACK/'stack_master/config/SIM/sim_params.yaml',
                              STACK/'utilities/nodes/race_manager/config/race_manager_params.yaml'])
    fingerprints={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in fingerprint_files if p.is_file()}
    if dest.exists():
        old=json.loads(dest.read_text())
        assert old.get('fingerprints')==fingerprints,'Source changed: use a new --run-name instead of reusing this evidence'
        print('CACHED',case,old['termination'],flush=True)
        return old
    planner.K=config['K'];planner.gen.manual_seed(seed)
    planner.spatial_nominal=None
    if getattr(planner,'selector',None) is not None:planner.selector.reset()
    base=config.get('base','smooth');planner.noise=base
    if config['method'] in ('qmc','qmc_fixed','halton'):
        planner.noise={'method':'qmc','base':base,'scheme':'halton' if config['method']=='halton' else 'sobol','reuse':config['method']=='qmc_fixed','seed':0}
    elif config['method'] in ('mean_anchor','controller_cost','controller_anchor','controller_prox','controller_prox_warp','controller_prox_lp','controller_prox_laguerre'):
        planner.noise={'method':'legacy','base':base}
        if config['method']!='mean_anchor':planner.noise['cost_geometry']='cpp'
        if config['method']!='controller_cost':planner.noise['include_mean']=True
        if config['method'] in ('controller_prox','controller_prox_warp','controller_prox_lp','controller_prox_laguerre'):planner.noise.update(prior_mode='proximal',prior_weight=.02,carry=True)
        if config['method'] in ('controller_prox_warp','controller_prox_lp','controller_prox_laguerre'):planner.noise['reproject_group_hold']=True
        if config['method']=='controller_prox_lp':planner.noise.update(method='spatial_lp',cutoff=config['cutoff'],order=2,grid_step=.02)
        if config['method']=='controller_prox_laguerre':planner.noise.update(method='spatial_laguerre',basis=config['basis'],length=1.5)
    elif config['method'] in ('nominal','proximal','reference_center','prox_curvature','nominal_curvature'):
        planner.noise={'method':'legacy','base':base,'prior_mode':'proximal','prior_weight':.02 if config['method'] in ('proximal','prox_curvature') else 0.,'carry':config['method']!='reference_center'}
        if config['method'] in ('prox_curvature','nominal_curvature'):planner.noise['projection']='curvature'
    elif config['method']=='curvature':
        planner.noise={'method':'legacy','base':base,'projection':'curvature'}
    elif config['method'] not in ('baseline','reference'):
        planner.noise={'method':'spatial_'+config['method'],'base':base,'cutoff':config['cutoff'],'basis':config['basis'],'length':1.5}
    if isinstance(planner.noise,dict):
        mppi_sampling.prepare_noise(planner.noise,planner.cost.radii,dtype=torch.float32)
    c.reset(seed,count)
    pp=NativePP(binary,pp_params)
    history=deque([(0.,0.)]*world.hist_len,maxlen=world.hist_len);acc_history=deque([0.]*10,maxlen=10)
    previous_velocity=None;previous_odom_time=None;previous_actual_velocity=None
    wp=None;command=np.zeros(2);next_control=0.;control_rows=[];trace=[];plan_ms=[];cpp_ms=[];ess=[];feasible=[];cost_stats=[]
    path_curvatures=[];planned_speeds=[]
    layout=[c.layout];lap_times=[];lap_start=0.;travel=0.;last_position=c.pose()[:2].copy();reason='timeout';stopped=0.;last_plan=0.
    cached_features={}
    original_features=planner.cost.feature_values
    def observe_features(samples,ctx):
        features=original_features(samples,ctx)
        if samples.shape[1]==planner.K:
            clean=(features['bubble']<=1e-12)&(features['curvature']<=1e-12)&(features['lat_accel']<=1e-12)&(features['long_accel']<=1e-12)
            clean&=(samples[...,1]>=0).all(-1)&(samples[...,1]<=10).all(-1)
            cached_features['feasible']=float(clean.float().mean())
        return features
    planner.cost.feature_values=observe_features
    wall_start=time.perf_counter()
    try:
        for frame in range(int(max_sim*100)):
            now=frame*.01;obs=c.obs;pose=c.pose()
            vx=float(obs['linear_vels_x'][0]);vy=float(obs.get('linear_vels_y',[0])[0]);wz=float(obs.get('ang_vels_z',[0])[0])
            if previous_actual_velocity is not None:acc_history.append((vx-previous_actual_velocity)/.01-wz*vy)
            previous_actual_velocity=vx
            if frame%5==0:
                bv=np.array([vx,vy]);dv=np.zeros(2) if previous_velocity is None else (bv-previous_velocity)/max(now-previous_odom_time,.001)
                acc=np.array([dv[0]-wz*vy,dv[1]+wz*vx]);previous_velocity=bv;previous_odom_time=now
                t0=time.perf_counter()
                inputs=world.observe(pose,bv,obs['scans'][0],np.asarray(history),acc)
                if config['method']=='reference':
                    j=int(np.argmin(((c.xy-pose[:2])**2).sum(1)))
                    indices=(j+np.arange(5,65))%len(c.xy)
                    co,si=math.cos(pose[2]),math.sin(pose[2])
                    xy=(c.xy[indices]-pose[:2])@np.array([[co,-si],[si,co]])-[world.offset,0.]
                    speed=np.full(len(xy),4.)
                else:xy,speed=planner.plan(inputs)
                plan_ms.append((time.perf_counter()-t0)*1000)
                wp=waypoints(xy,speed,pose,world.offset)
                path_curvatures.append(float(np.max(np.abs(wp[:,5]))));planned_speeds.append(float(np.mean(speed)))
                history.append((float(command[0]),float(command[1])))
                w=planner.last['weights'] if config['method']!='reference' else torch.full((1,planner.K),1/planner.K)
                ess.append(float(1/(w*w).sum()))
                feasible.append(cached_features.get('feasible',0.))
                last_plan=now
            if now+1e-9>=next_control and wp is not None:
                j=int(np.argmin(((c.xy-pose[:2])**2).sum(1)))
                d=float(np.dot(pose[:2]-c.xy[j],[-math.sin(c.yaw[j]),math.cos(c.yaw[j])]))
                t0=time.perf_counter();command=pp.step(pose,wp,vx,[float(c.s[j]),d,vx,vy],list(acc_history),c.length);cpp_ms.append((time.perf_counter()-t0)*1000)
                control_rows.append([now,float(command[0]),float(command[1])]);next_control+=.025
            j,collision=c.advance(command)
            pose=c.pose();travel+=float(np.linalg.norm(pose[:2]-last_position));last_position=pose[:2].copy()
            elapsed=(frame+1)*.01
            stopped=stopped+.01 if elapsed>3 and abs(vx)<.1 else 0.
            if frame%5==0 or collision:
                lateral=float(np.dot(pose[:2]-c.xy[j],[-math.sin(c.yaw[j]),math.cos(c.yaw[j])]))
                trace.append([elapsed,float(pose[0]),float(pose[1]),vx,float(command[0]),float(command[1]),lateral,len(lap_times),float(c.env.unwrapped.sim.agents[0].state[2])])
            if collision:reason='contact_'+collision;break
            if stopped>=5:reason='stalled';break
            if c.progress>=c.length:
                c.progress-=c.length;lap_times.append(elapsed-lap_start);lap_start=elapsed
                print('LAP',case,len(lap_times),round(lap_times[-1],3),flush=True)
                if len(lap_times)>=laps:reason='completed';break
                c.layout=c.place(len(lap_times));layout.append(c.layout)
        controls=np.asarray(control_rows);dt=np.diff(controls[:,0]);delta=np.diff(controls[:,2])
        duration=max(float(dt.sum()),1e-9)
        result={'config':config,'seed':seed,'requested_obstacles':count,'actual_obstacles_per_lap':[len(x) for x in layout],
                'sampling_config':planner.noise,'fingerprints':fingerprints,
                'effective_cost':{'lambda':float(planner.log_lam.exp()),'features':list(planner.cost.features),'weights':planner.cost.w.tolist(),'bubble_radius':planner.cost.bubble_radius,'collision_margin':planner.cost.collision_margin,'a_lat_max':planner.cost.a_lat_max,'sigma_min_squared':planner.var_min.tolist()},
                'lap_target':laps,'completed_laps':len(lap_times),'termination':reason,'elapsed_sim_s':elapsed,'lap_times_s':lap_times,
                'best_lap_s':min(lap_times) if lap_times else None,'mean_lap_s':float(np.mean(lap_times)) if lap_times else None,
                'mean_speed_mps':float(np.mean(np.asarray(trace)[:,3])),'travel_m':travel,
                'steer_rms_rad':float(np.sqrt(np.mean(controls[:,2]**2))),
                'steer_rate_rms_rad_s':float(np.sqrt(np.sum(delta**2/dt)/duration)),
                'steer_rate_p95_rad_s':float(np.percentile(np.abs(delta/dt),95)),
                'steer_total_variation_per_m':float(np.abs(delta).sum()/max(travel,.001)),
                'global_raceline_offset_rms_m':float(np.sqrt(np.mean(np.asarray(trace)[:,6]**2))),
                'path_max_curvature_p50_p95':np.percentile(path_curvatures,[50,95]).tolist(),
                'planned_speed_mean_mps':float(np.mean(planned_speeds)),
                'planning_ms':dict(zip(['p50','p95','max'],np.percentile(plan_ms,[50,95,100]).tolist())),
                'cpp_ms_p95':float(np.percentile(cpp_ms,95)),
                'ess_mean':float(np.mean(ess)),'ess_normalized_mean':float(np.mean(ess)/planner.K),
                'cost_constraint_pass_fraction':float(np.mean(feasible)),
                'layout':layout,'trace_columns':['t','x','y','vx','target_speed','steer','global_lateral','lap','actual_steer'],
                'trace':trace,'wall_s':time.perf_counter()-wall_start,
                'scope':'Selected frozen checkpoint + compiled team C++ PP; GT-input diagnostic, no ROS transport; first contact terminates; not official scoring. CPP profile and source hashes are recorded.',
                'protocol':{'physics_hz':100,'planner_hz':20,'cpp_hz':40,'initial_global_waypoint':5,'control_physics_tick_pattern':[2,3],'gt_inputs':True,'ros_transport':False,'first_contact_terminates':True,'reverse':False}}
        dest.write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print('CASE_RESULT',json.dumps({k:v for k,v in result.items() if k not in ['layout','trace']}),flush=True)
        return result
    finally:
        planner.cost.feature_values=original_features;pp.close();mppi_sampling.sample_noise=ORIGINAL_NOISE


def main():
    global HERE,STACK,MAP,MODEL,CONFIG
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--methods',nargs='+',default=['baseline','lp','laguerre'])
    p.add_argument('--K',nargs='+',type=int,default=[256])
    p.add_argument('--seeds',nargs='+',type=int,default=[2026])
    p.add_argument('--obstacles',type=int,default=9)
    p.add_argument('--laps',type=int,default=3)
    p.add_argument('--max-sim',type=float,default=180)
    p.add_argument('--cutoff',type=float,default=.20)
    p.add_argument('--basis',type=int,default=4)
    p.add_argument('--gap',action='store_true')
    p.add_argument('--run-name',default='screen')
    p.add_argument('--profile',choices=['main','readme','fast'],default='main')
    p.add_argument('--race-stack',type=Path,default=STACK)
    p.add_argument('--map-dir',type=Path,required=True,help='Unmodified Berlin map directory, including global_waypoints.json')
    p.add_argument('--work-dir',type=Path,default=HERE)
    p.add_argument('--checkpoint',type=Path,default=MODEL)
    p.add_argument('--config',type=Path,default=CONFIG)
    a=p.parse_args()
    HERE=a.work_dir.resolve();STACK=a.race_stack.resolve();MAP=a.map_dir.resolve();MODEL=a.checkpoint.resolve();CONFIG=a.config.resolve()
    torch.set_num_threads(2)
    root=HERE/'results'/a.run_name;root.mkdir(parents=True,exist_ok=True)
    c=Course(root/'environment')
    world,planner,_,config=load(CONFIG,MODEL,race_stack=str(HERE/'assets'))
    if config['track']['map_name']!='berlin':raise ValueError('This research screen requires a Berlin config; do not silently change the raceline')
    # This profile reconstructs tracked fast.yaml settings with the available p60
    # checkpoint. It is NOT claimed to recover the unshared t148 model.
    if a.profile=='fast':
        planner.var_min=torch.tensor([.12,.5])**2;planner.log_lam=torch.tensor(math.log(2.))
        planner.cost.w[planner.cost.features.index('collision')]=5.
        planner.cost.w[planner.cost.features.index('smooth_theta')]=10.
        planner.cost.bubble_radius=.3;planner.cost.collision_margin=.6;planner.cost.a_lat_max=14.
        planner.cost.collision_v_ref=10.;planner.cost.collision_a=1.
    if a.gap:
        from gap_select import GapSelector
        planner.selector=GapSelector(planner.cost.radii,world.beam_angles,hold_bonus=200.)
    configs=[{'method':m,'K':k,'cutoff':a.cutoff,'basis':a.basis,'gap':a.gap,'profile':a.profile,'base':'smooth_vshift' if a.profile=='fast' else 'smooth'} for k in a.K for m in a.methods]
    try:
        rows=[]
        for seed in a.seeds:
            for config in configs:
                row=run(c,world,planner,config,seed,a.obstacles,a.laps,a.max_sim,root)
                rows.append({k:v for k,v in row.items() if k not in ['layout','trace']})
                (root/'latest_summary.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2))
    finally:c.close()


if __name__=='__main__':main()
