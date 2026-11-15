"""Deterministic offline use of the same course physics and obstacle generator."""
import json
import math
import random
from pathlib import Path

import gymnasium as gym
import numpy as np
import rclpy
import yaml
from PIL import Image
from f110_gym.envs.base_classes import RaceCar
from f1tenth_gym_ros.map_selection import prefer_orig_map_yaml, map_yaml_stem
from race_manager.obstacle_spawner import ObstacleManager

from paths import RACE_STACK
ROOT=RACE_STACK
WHEELBASE=.3302
CONTROL_STEPS=5
CONTROL_DT=.05


def preprocess(scan):
    scan=np.asarray(scan,dtype=np.float32)
    if len(scan)==1080:
        scan=np.append(scan,scan[-1])
    return np.clip(np.nan_to_num(scan,nan=10.,posinf=10.,neginf=0.),0.,10.)[::2,None]


class Course:
    def __init__(self,out):
        self.out=Path(out);self.out.mkdir(parents=True,exist_ok=True)
        self.map_yaml=Path(prefer_orig_map_yaml(str(ROOT/'stack_master/maps/hyhall12/hyhall12.yaml')))
        config=yaml.safe_load(self.map_yaml.read_text())
        image=Path(config['image'])
        if not image.is_absolute(): image=self.map_yaml.parent/image
        self.image=np.asarray(Image.open(image).convert('L'))
        self.resolution=config['resolution'];self.origin=np.array(config['origin'][:2])
        params=yaml.safe_load((ROOT/'stack_master/config/SIM/sim_params.yaml').read_text())
        self.env=gym.make('f110_gym:f110-v1',map=map_yaml_stem(str(self.map_yaml)),map_ext='.png',params=params,num_agents=1,disable_env_checker=True)
        raw=json.loads((ROOT/'stack_master/maps/hyhall12/global_waypoints.json').read_text())
        w=raw['global_traj_wpnts_iqp']['wpnts']
        self.xy=np.array([[p['x_m'],p['y_m']] for p in w]);self.s=np.array([p['s_m'] for p in w])
        self.yaw=np.unwrap(np.array([p['psi_rad'] for p in w]))
        self.length=float(self.s[-1]+np.linalg.norm(self.xy[-1]-self.xy[0]))
        self.interp_s=np.r_[self.s,self.length]
        self.interp_xy=np.vstack([self.xy,self.xy[0]])
        closing=self.yaw[-1]+math.atan2(math.sin(self.yaw[0]-self.yaw[-1]),math.cos(self.yaw[0]-self.yaw[-1]))
        self.interp_yaw=np.r_[self.yaw,closing]
        spawn=yaml.safe_load((ROOT/'utilities/nodes/race_manager/config/race_manager_params.yaml').read_text())['obstacle_spawner']['ros__parameters']
        spawn.update(waypoints_file=str(ROOT/'stack_master/maps/hyhall12/global_waypoints.json'),seed=1000,num_obstacles=4)
        path=self.out/'spawner_params.yaml';path.write_text(yaml.safe_dump({'obstacle_spawner':{'ros__parameters':spawn}}))
        rclpy.init(args=['--ros-args','--params-file',str(path)])
        self.spawner=ObstacleManager()
        from rclpy.logging import LoggingSeverity
        self.spawner.get_logger().set_level(LoggingSeverity.WARN)

    def layout(self,seed,empty=False):
        if empty:
            self.obstacles=[]
        else:
            self.spawner.rng=random.Random(seed);self.spawner.place()
            self.obstacles=[(c.x,c.y,c.theta,.3,.3) for c in self.spawner.current]
        RaceCar.static_obstacles=list(self.obstacles)
        return self.obstacles

    def reset(self,index=5,offset=0.,yaw_error=0.,speed=0.,noise_seed=12345):
        yaw=float(self.yaw[index]);p=self.xy[index]+offset*np.array([-math.sin(yaw),math.cos(yaw)])
        # RaceCar.reset creates scan_rng from agent.seed. Set that source first;
        # assigning scan_rng here alone is overwritten by env.reset.
        # Historical speed_evidence_v1 used fixed effective noise seed 12345;
        # its exact source is archived under results/speed_evidence_v1/source_used.
        self.env.unwrapped.sim.agents[0].seed=int(noise_seed)
        self.obs,_,_,_=self.env.reset(poses=np.array([[p[0],p[1],yaw+yaw_error]]))
        if speed:
            self.env.unwrapped.sim.agents[0].state[3]=speed
            self.obs,_,_,_=self.env.step(np.array([[0.,speed]]))
        self.previous=float(self.s[index]);self.progress=0.
        return self.obs

    def pose(self):
        o=self.obs
        return np.array([o['poses_x'][0],o['poses_y'][0],o['poses_theta'][0],o['linear_vels_x'][0]])

    def step(self,steering,speed):
        collision=None
        for _ in range(CONTROL_STEPS):
            self.obs,_,_,_=self.env.step(np.array([[steering,speed]]))
            collision=self.env.unwrapped.sim.agents[0].collision_kind
            if collision: break
        pose=self.pose();nearest=int(np.argmin(((self.xy-pose[:2])**2).sum(axis=1)))
        now=float(self.s[nearest]);self.progress+=(now-self.previous+self.length/2)%self.length-self.length/2;self.previous=now
        return collision

    def close(self):
        self.spawner.destroy_node();rclpy.shutdown();self.env.close()
