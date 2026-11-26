"""Local predictive filter for MPPI / TinyLidarNet commands.

No map, global pose, simulator object list or hidden simulator state is accepted.
The internal steering/slip observer starts at rest, advances from command history,
and is corrected with local speed/yaw-rate measurements. Original policy weights
are frozen. This is an explicit robotics safety filter, not a newly trained NN.
"""
import math
import time
import numpy as np
from numba import njit
from f110_gym.envs.dynamic_models import vehicle_dynamics_st, pid

PARAMETER_NAMES=('mu','C_Sf','C_Sr','lf','lr','h','m','I','s_min','s_max',
                 'sv_min','sv_max','v_switch','a_max','v_min','v_max')


@njit(cache=True)
def dynamics(x,u,p):
    return vehicle_dynamics_st(x,u,p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],
                               p[8],p[9],p[10],p[11],p[12],p[13],p[14],p[15])


@njit(cache=True)
def advance(x,delta,speed,p,dt=.01):
    a,sv=pid(speed,delta,x[3],x[2],p[11],p[13],p[15],p[14])
    u=np.array([sv,a])
    k1=dynamics(x,u,p);k2=dynamics(x+dt*k1*.5,u,p)
    k3=dynamics(x+dt*k2*.5,u,p);k4=dynamics(x+dt*k3,u,p)
    return x+(dt/6.)*(k1+2*k2+2*k3+k4)


@njit(cache=True)
def forecast(state,buffer,commands,points,p,steps,margin):
    """Return first contact times and minimum local clearance for each command."""
    result=np.zeros((len(commands),4))
    for j in range(len(commands)):
        x=state.copy();b0,b1=buffer[0],buffer[1]
        collision_time=(steps+1)*.01;minimum=10.
        for i in range(steps):
            delta=b0;b0=b1;b1=commands[j,0]
            x=advance(x,delta,commands[j,1],p)
            cy=math.cos(x[4]);sy=math.sin(x[4]);occupied=False
            # Physical body plus the simulator's laser-front iTTC region.
            front=.44 if x[3]>.15 else .29
            for k in range(len(points)):
                dx=points[k,0]-x[0];dy=points[k,1]-x[1]
                along=dx*cy+dy*sy;side=-dx*sy+dy*cy
                ex=max(-.29-along,along-front,0.)
                ey=max(abs(side)-.1016,0.)
                clearance=math.sqrt(ex*ex+ey*ey)
                minimum=min(minimum,clearance)
                if along>-.29-margin and along<front+margin and abs(side)<.1016+margin:
                    occupied=True
            if occupied:
                collision_time=(i+1)*.01;break
        result[j,0]=collision_time;result[j,1]=minimum
        result[j,2]=x[0];result[j,3]=x[1]
    return result


class DynamicGuard:
    def __init__(self,params,config):
        self.params=np.asarray([params[k] for k in PARAMETER_NAMES],np.float64)
        self.config=config;self.angles=np.linspace(-2.35,2.35,1080)
        self.reset()

    def reset(self):
        self.state=np.zeros(7,np.float64);self.buffer=np.zeros(2,np.float64)
        self.previous=(0.,0.);self.latencies=[];self.last_info={}

    def observe(self,speed,yaw_rate):
        self.state[:2]=0.;self.state[4]=0.
        self.state[3]=float(speed);self.state[5]=float(yaw_rate)

    def commit(self,delta,speed):
        self.state=advance(self.state,self.buffer[0],speed,self.params)
        self.buffer=np.array([self.buffer[1],delta],np.float64)
        self.previous=(float(delta),float(speed))

    def command(self,scan,speed,yaw_rate,main,tln):
        start=time.perf_counter();self.observe(speed,yaw_rate)
        cfg=self.config;boost=cfg.get('boost',1.04)
        commands=[(main[0],min(10.,main[1]*boost)),tuple(main),tuple(tln)]
        labels=['boosted_main','main','original_tln']
        for delta in [tln[0],main[0],self.previous[0],-.36,-.18,0.,.18,.36]:
            for target_speed in cfg.get('speeds',[0.,2.5,4.]):
                commands.append((float(delta),float(target_speed)))
                labels.append('filtered_tln' if delta==tln[0] else 'alternative')
        scan=np.nan_to_num(np.asarray(scan,np.float64),nan=10.,posinf=10.,neginf=0.)
        good=(scan>.03)&(scan<9.95)
        points=np.c_[scan[good]*np.cos(self.angles[good])+.27,scan[good]*np.sin(self.angles[good])]
        steps=int(round(cfg.get('horizon',.35)*100));margin=cfg.get('margin',.015)
        stats=forecast(self.state,self.buffer,np.asarray(commands),points,self.params,steps,margin)
        safe=stats[:,0]>steps*.01
        # Keep native MPPI when a constant-command forecast is clear. A small
        # speed increase has its own independent forecast, and is logged.
        if safe[0]:index=0
        elif safe[1]:index=1
        elif safe[2]:index=2
        else:
            scores=3.*stats[:,0]+.20*stats[:,1]+.10*stats[:,2]
            scores-=.08*np.abs(np.array(commands)[:,0]-tln[0])
            scores-=.04*np.abs(np.array(commands)[:,0]-self.previous[0])
            scores+=.02*np.minimum(np.array(commands)[:,1],4.)
            scores+=safe*10.
            index=int(np.argmax(scores))
        self.last_info={'choice':labels[index],'index':index,'main_ttc':float(stats[1,0]),
                        'tln_ttc':float(stats[2,0]),'chosen_ttc':float(stats[index,0]),
                        'any_safe':bool(safe.any()),'clearance':float(stats[index,1])}
        self.latencies.append((time.perf_counter()-start)*1000)
        return commands[index]
