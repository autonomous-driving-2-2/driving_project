"""Prospective racing trials of local dynamic safety filtering."""
import argparse,json,time
from collections import Counter
from pathlib import Path
import numpy as np
import yaml
import sim
from search_hybrid_racing import ROOT,PLAN,dump,summary,Experiment
from lidar_dynamic_guard import DynamicGuard
from paths import load_selection


def configurations():
    out=[{'name':'baseline','family':'main'}]
    for horizon,boost,margin in [(.25,1.04,.015),(.35,1.04,.015),(.45,1.04,.015),
                               (.35,1.08,.015),(.35,1.,.015),(.35,1.04,.03)]:
        out.append({'name':f'dynamic_h{horizon}_speed{boost}_m{margin}',
                    'family':'dynamic','horizon':horizon,'boost':boost,'margin':margin})
    for horizon in [.35,.45,.55]:
        out.append({'name':f'dynamic_creep_h{horizon}_speed1.04','family':'dynamic',
                    'horizon':horizon,'boost':1.04,'margin':.015,'speeds':[0.,.5,1.,1.5,2.5,4.]})
    return out


class DynamicExperiment(Experiment):
    def run(self,config,seed,split):
        if config.get('family')!='dynamic':return super().run(config,seed,split)
        dest=ROOT/split/config['name']/f'{seed}.json'
        if dest.exists():
            d=json.loads(dest.read_text());assert d['config']==config
            return {k:v for k,v in d.items() if k not in ['rows','layout']}
        c,m=self.c,self.m;c.layout(seed);c.reset(noise_seed=200007+seed);m.reset();self.tln.ema=0.
        params=yaml.safe_load((sim.ROOT/'stack_master/config/SIM/sim_params.yaml').read_text())
        guard=DynamicGuard(params,config);rows=[];counts=Counter();main=(0.,0.);command=(0.,0.)
        travel=0.;last_pose=c.pose().copy();reason='timeout';observer_error=0.
        started=time.perf_counter()
        for frame in range(2500):
            scan=c.obs['scans'][0];pose=c.pose();wz=float(c.obs.get('ang_vels_z',[0.])[0])
            td,tv,_=self.tln.command(scan)
            if frame%5==0:
                main=m.course_proposal(c)
                command=guard.command(scan,pose[3],wz,main,(td,tv));counts[guard.last_info['choice']]+=1
                m.commit(command)
            else:guard.observe(pose[3],wz)
            guard.commit(*command)
            hit=c.step(*command)
            # Diagnostic only: hidden state is NEVER given to the guard.
            physical=c.env.unwrapped.sim.agents[0].state
            if not hit:observer_error=max(observer_error,float(np.max(np.abs(guard.state[[2,3,5,6]]-physical[[2,3,5,6]]))))
            pose=c.pose();travel+=float(np.linalg.norm(pose[:2]-last_pose[:2]));last_pose=pose.copy()
            elapsed=(frame+1)*.01
            if frame%5==0 or hit:rows.append({'t':elapsed,'pose':pose.tolist(),'delta':float(command[0]),'speed':float(command[1]),
                'progress_m':c.progress,'travel_m':travel,'guard':dict(guard.last_info)})
            if hit:reason='collision_'+hit;break
            if c.progress>=c.length and travel>=.75*c.length:reason='lap';break
        d={'config':config,'seed':seed,'obstacle_count':len(c.obstacles),'termination':reason,'success':reason=='lap',
           'elapsed_s':elapsed,'penalized_time_s':elapsed if reason=='lap' else 25.,'progress_m':c.progress,'travel_m':travel,
           'counts':dict(counts),'layout':c.obstacles,'rows':rows,'observer_max_error':observer_error,
           'guard_latency_ms':dict(zip(['p50','p95','max'],np.percentile(guard.latencies[1:] or guard.latencies,[50,95,100]).tolist())),
           'wall_time_s':time.perf_counter()-started}
        dump(dest,d);print('DYNAMIC_RACE',split,config['name'],seed,reason,round(elapsed,2),dict(counts),flush=True)
        return {k:v for k,v in d.items() if k not in ['rows','layout']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['develop','validate','test'])
    parser.add_argument('--names',nargs='*');parser.add_argument('--screen',action='store_true');args=parser.parse_args()
    assert not args.screen or args.stage=='develop','Screening is development only'
    x=DynamicExperiment()
    try:
        cfgs=configurations();split='development' if args.stage=='develop' else args.stage
        if args.stage=='develop':
            selected=cfgs if not args.names else [c for c in cfgs if c['name']=='baseline' or c['name'] in args.names]
            seeds=PLAN['development_seeds']
            if args.screen:seeds=seeds[-2:]+seeds[:-2]
        else:
            selection=load_selection();selected=[cfgs[0],selection['selected_config']]
            seeds=PLAN['validation_seeds'] if args.stage=='validate' else PLAN['held_out_test_seeds']
            if args.stage=='test':
                assert selection.get('validation_passed')
                frozen=ROOT/'frozen_test_config.json'
                if frozen.exists():assert json.loads(frozen.read_text())==selected[-1]
                else:dump(frozen,selected[-1])
        baseline=[x.run(cfgs[0],s,split) for s in seeds]
        results=[]
        for cfg in selected:
            cases=[]
            if cfg['name']=='baseline':cases=baseline
            else:
                for s in seeds:
                    cases.append(x.run(cfg,s,split))
                    if args.screen and len(cases)==2 and any(r['termination']=='timeout' for r in cases):
                        print('SCREEN_REJECT',cfg['name'],'development timeouts; incomplete experiment retained',flush=True);break
            row=summary(cfg,cases,baseline);results.append(row)
            dump(ROOT/(split+'_dynamic_summary.json'),results)
            print('DYNAMIC_CONFIG',json.dumps({k:v for k,v in row.items() if k!='cases'}),flush=True)
    finally:x.c.close()


if __name__=='__main__':main()
