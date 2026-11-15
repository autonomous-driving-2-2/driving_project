"""Develop a LiDAR-only handover supervisor, then freeze before unseen races.

The teammate checkpoint/cost/sampling remain unchanged. Every intervention and
speed override is logged; development tuning is not held-out evidence.
"""
import argparse,hashlib,json,math,time
from pathlib import Path
from collections import Counter
import numpy as np
import sim
from mppi_tln_bridge import MppiDriver
from tln_policy import Policy,BASE
from paths import RESULTS,MPPI_DIR,load_selection

ROOT=RESULTS
PLAN={'map':'hyhall12_orig','obstacles_requested':9,'physics_hz':100,'mppi_hz':20,'tln_hz':100,
 'development_seeds':list(range(9700,9708)), 'validation_seeds':list(range(10000,10008)),
 'held_out_test_seeds':list(range(10300,10320)),
 'checkpoint_fixed':True,'injected_faults_in_primary_races':False,
 'student_runtime_inputs':'LiDAR, local speed, previous actual command, latest MPPI proposal; no true obstacle boxes or future state',
 'episode':'standing start waypoint5, one forward circuit, no contact, max25simseconds',
 'metric':'collisions and timeouts; lap times paired only on races both finish; failures charged25s only for secondary penalized time',
 'acceptance':'strictly fewer collisions, no more timeouts, no fewer finishes, faster mean paired common completed laps',
 'model_selection':'development then validation; frozen selected policy before heldout; report every test attempt',
 'lap_scope':'deterministic F1TENTH physical circuit; official ROS race score checked separately if feasible'}
sim.CONTROL_STEPS=1;sim.CONTROL_DT=.01


def dump(path,data):
    path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(data,ensure_ascii=False,indent=2))


class LidarArc:
    def __init__(self):
        self.angles=np.linspace(-2.35,2.35,1080)
        self.distances=np.linspace(.05,5.,51)
    def free(self,scan,deltas,margin=.025):
        scan=np.nan_to_num(np.asarray(scan),nan=10.,posinf=10.,neginf=0.)
        good=(scan>.03)&(scan<9.95)
        pts=np.c_[scan[good]*np.cos(self.angles[good])+.27,scan[good]*np.sin(self.angles[good])]
        answer=[]
        for delta in deltas:
            k=math.tan(float(delta))/.3302;yaw=k*self.distances
            x=self.distances if abs(k)<1e-8 else np.sin(yaw)/k
            y=np.zeros_like(x) if abs(k)<1e-8 else (1-np.cos(yaw))/k
            dx=pts[:,0,None]-x;dy=pts[:,1,None]-y
            along=dx*np.cos(yaw)+dy*np.sin(yaw);side=-dx*np.sin(yaw)+dy*np.cos(yaw)
            occupied=((along>=-.29-margin)&(along<=.44+margin)&(np.abs(side)<=.1016+margin)).any(axis=0)
            index=np.flatnonzero(occupied)
            answer.append(float(self.distances[index[0]]) if len(index) else 5.2)
        return np.asarray(answer)


class Experiment:
    def __init__(self):
        ROOT.mkdir(parents=True,exist_ok=True)
        if (ROOT/'plan.json').exists():assert json.loads((ROOT/'plan.json').read_text())==PLAN
        else:dump(ROOT/'plan.json',PLAN)
        self.c=sim.Course(ROOT/'environment');self.m=MppiDriver();self.tln=Policy(BASE,'original');self.arc=LidarArc()
        self.c.spawner.num_obstacles=9
    def run(self,config,seed,split):
        destination=ROOT/split/config['name']/f'{seed}.json'
        if destination.exists():
            d=json.loads(destination.read_text());assert d['config']==config;return {k:v for k,v in d.items() if k not in ['rows','layout']}
        c,m=self.c,self.m;c.layout(seed);c.reset(noise_seed=200007+seed);m.reset();self.tln.ema=0.
        previous=0.;active=False;entered=-10.;last_exit=-10.;events=[];rows=[];reason='timeout'
        start=float(c.env.unwrapped.current_time);last_pose=c.pose().copy();travel=0.
        checks=Counter();main=(0.,0.);free_main=free_tln=free_previous=5.2;selected=0.;recovery_free=5.2
        family=config.get('family','main');boost=float(config.get('boost',1.))
        for frame in range(2500):
            pose=c.pose();scan=c.obs['scans'][0];now=float(c.env.unwrapped.current_time)-start
            td,tv,_=self.tln.command(scan)
            if family=='tln':
                delta,speed=td,tv
            else:
                if frame%5==0:
                    main=m.course_proposal(c)
                    deltas=[main[0],td,previous]
                    if config.get('grid',False):deltas+=[-.36,-.18,0.,.18,.36]
                    frees=self.arc.free(scan,deltas,config.get('margin',.025))
                    free_main,free_tln,free_previous=frees[:3]
                    checks['monitor']+=1
                    incoming=min(free_main,free_previous+.20)
                    risk=incoming/max(abs(pose[3]),.5)<config.get('ttc',.30)
                    if family in ['hybrid','blend']:
                        if not active and risk and now-last_exit>=config.get('cooldown',.10):
                            active=True;entered=now;checks['entry']+=1
                            events.append({'t':now,'event':'enter','free_mppi':free_main,'free_tln':free_tln,'speed':float(pose[3])})
                        elif active and now-entered>=config.get('min_hold',.15) and free_main/max(abs(pose[3]),.5)>config.get('exit_ttc',.6):
                            active=False;last_exit=now;checks['exit']+=1
                            events.append({'t':now,'event':'exit'})
                    selected=td;recovery_free=free_tln
                    if config.get('grid',False):
                        score=frees-.35*np.abs(np.asarray(deltas)-td)-.15*np.abs(np.asarray(deltas)-previous)
                        index=int(np.argmax(score))
                        if frees[index]>free_tln+.10:
                            selected=float(deltas[index]);recovery_free=float(frees[index]);checks['grid_choice']+=1
                if active:
                    delta=selected if config.get('grid',False) else td
                    safe=math.sqrt(max(0.,2*config.get('brake_accel',6.)*(recovery_free-config.get('distance_margin',.25))))
                    speed=min(tv,safe,config.get('recovery_cap',6.5))
                    if now-entered<config.get('brake_time',0.):speed=0.;checks['brake_frames']+=1
                    checks['recovery_frames']+=1
                else:
                    delta=main[0];speed=main[1]
                    if family=='blend':
                        alpha=config.get('alpha',.15)
                        if min(free_main,free_tln)>config.get('blend_clearance',1.2):
                            delta=(1-alpha)*delta+alpha*td;checks['blend_frames']+=1
                    if boost!=1. and family in ['main','hybrid','blend'] and free_main/max(abs(pose[3]),.5)>config.get('boost_ttc',.7):
                        speed=min(10.,speed*boost);checks['boost_frames']+=int(boost!=1.)
                if frame%5==0:m.commit((delta,speed))
            hit=c.step(float(delta),float(speed));previous=float(delta)
            pose=c.pose();travel+=float(np.linalg.norm(pose[:2]-last_pose[:2]));last_pose=pose.copy()
            elapsed=float(c.env.unwrapped.current_time)-start
            if frame%5==0 or hit:rows.append({'t':elapsed,'pose':pose.tolist(),'delta':float(delta),'speed':float(speed),
                'progress_m':c.progress,'travel_m':travel,'active':active,'free_main':float(free_main),'free_tln':float(free_tln)})
            if hit:reason='collision_'+hit;break
            if c.progress>=c.length and travel>=.75*c.length:reason='lap';break
        d={'config':config,'seed':seed,'obstacle_count':len(c.obstacles),'termination':reason,'success':reason=='lap',
           'elapsed_s':elapsed,'penalized_time_s':elapsed if reason=='lap' else 25.,'progress_m':c.progress,'travel_m':travel,
           'events':events,'counts':dict(checks),'layout':c.obstacles,'rows':rows,
           'checkpoint_sha256':hashlib.sha256((MPPI_DIR/'checkpoint.pt').read_bytes()).hexdigest()}
        dump(destination,d)
        print('HYBRID_RACE',split,config['name'],seed,reason,round(elapsed,2),'entries',checks['entry'],flush=True)
        return {k:v for k,v in d.items() if k not in ['rows','layout']}


def summary(config,rows,baseline):
    by={r['seed']:r for r in baseline};common=[r for r in rows if r['success'] and by[r['seed']]['success']]
    base_mean=float(np.mean([by[r['seed']]['elapsed_s'] for r in common])) if common else None
    mean=float(np.mean([r['elapsed_s'] for r in common])) if common else None
    return {'name':config['name'],'config':config,'completed':sum(r['success'] for r in rows),'total':len(rows),
      'collisions':sum(r['termination'].startswith('collision') for r in rows),'timeouts':sum(r['termination']=='timeout' for r in rows),
      'paired_completed':len(common),'baseline_paired_mean_s':base_mean,'candidate_paired_mean_s':mean,
      'paired_improvement_pct':None if not common else 100*(base_mean-mean)/base_mean,
      'penalized_mean_s':float(np.mean([r['penalized_time_s'] for r in rows])),'cases':rows}


def configurations():
    result=[{'name':'baseline','family':'main'},{'name':'tln_only','family':'tln'}]
    for boost in [1.04,1.08]:result.append({'name':f'speed{boost}','family':'main','boost':boost})
    for ttc,brake,grid,boost in [( .25,0.,False,1.),(.35,.12,False,1.),(.35,.15,True,1.),
                               (.50,.15,True,1.),(.35,.15,True,1.04),(.35,.15,True,1.08),
                               (.25,0.,False,1.04),(.35,.08,False,1.08)]:
        result.append({'name':f'gate{ttc}_brake{brake}_grid{int(grid)}_speed{boost}','family':'hybrid',
                       'ttc':ttc,'brake_time':brake,'grid':grid,'boost':boost})
    for alpha in [.15,.30]:
        result.append({'name':f'blend{alpha}_speed1.04','family':'blend','alpha':alpha,'boost':1.04,'ttc':.3,'brake_time':.1})
    return result


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['pilot','develop','validate','test']);p.add_argument('--names',nargs='*');p.add_argument('--screen',action='store_true');args=p.parse_args()
    assert not args.screen or args.stage in ['pilot','develop']
    x=Experiment()
    try:
        configs=configurations()
        if args.stage in ['pilot','develop']:
            selected=configs if not args.names else [c for c in configs if c['name'] in args.names or c['name']=='baseline']
            seeds=PLAN['development_seeds'];split='development'
            if args.screen:seeds=seeds[-2:]+seeds[:-2]
            if args.stage=='pilot' and not args.names:selected=configs[:4]
        else:
            selection=load_selection()
            selected=[configs[0],selection['selected_config']]
            seeds=PLAN['validation_seeds'] if args.stage=='validate' else PLAN['held_out_test_seeds'];split=args.stage
            if args.stage=='test':
                assert selection.get('validation_passed'), 'Freeze after validation before heldout'
                frozen=ROOT/'frozen_test_config.json'
                if frozen.exists():assert json.loads(frozen.read_text())==selection['selected_config']
                else:dump(frozen,selection['selected_config'])
        baseline=[x.run(configs[0],s,split) for s in seeds]
        rows=[]
        for cfg in selected:
            cases=[]
            if cfg['name']=='baseline':cases=baseline
            else:
                for s in seeds:
                    cases.append(x.run(cfg,s,split))
                    if args.screen and len(cases)==2 and any(r['termination']=='timeout' for r in cases):
                        print('SCREEN_REJECT',cfg['name'],'development timeouts; incomplete experiment retained',flush=True);break
            row=summary(cfg,cases,baseline);rows.append(row);dump(ROOT/(split+'_summary.json'),rows)
            print('HYBRID_CONFIG',json.dumps({k:v for k,v in row.items() if k!='cases'}),flush=True)
    finally:x.c.close()


if __name__=='__main__':main()
