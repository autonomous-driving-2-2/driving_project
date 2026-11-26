"""Prespecified fault robustness of frozen policies on another unseen cohort.

Faults are deliberately injected, not intrinsic failures observed in the MPPI.
No checkpoint, safety threshold or action code is selected from these results.
"""
import json,math
from pathlib import Path
from search_dynamic_racing import DynamicExperiment
from search_hybrid_racing import ROOT,dump,summary
from paths import load_selection

PROTOCOL={'seeds':list(range(10600,10608)),'faults':['stale_plan','pose_bias'],
    'onset_sim_s':2.,'duration_sim_s':1.,'pose_bias_lateral_m':.25,'pose_bias_yaw_deg':12.,
    'onset':'fixed simulator time, not future failure lookup',
    'interpretation':'artificial stress test; separate from fault-free primary test; no tuning on results'}


def main():
    selection=load_selection();assert selection['validation_passed']
    dest=ROOT/'fault_protocol.json'
    if dest.exists():assert json.loads(dest.read_text())==PROTOCOL
    else:dump(dest,PROTOCOL)
    x=DynamicExperiment();original=x.m.course_proposal;state={}
    def faulty(c,pose_error=(0.,0.)):
        now=float(c.env.unwrapped.current_time);active=2.<=now<3.
        if active and state['fault']=='stale_plan':return state.get('last',(0.,0.))
        if active:
            sign=1 if state['seed']%2==0 else -1
            command=original(c,(sign*.25,sign*math.radians(12.)))
        else:command=original(c,pose_error)
        state['last']=command;return command
    x.m.course_proposal=faulty;results={}
    try:
        for fault in PROTOCOL['faults']:
            rows=[];baseline=[]
            for cfg in [{'name':'baseline','family':'main'},selection['selected_config']]:
                cases=[]
                for seed in PROTOCOL['seeds']:
                    state.clear();state.update(fault=fault,seed=seed)
                    cases.append(x.run(cfg,seed,'fault_'+fault))
                if cfg['name']=='baseline':baseline=cases
                r=summary(cfg,cases,baseline);rows.append(r)
                results[fault]=rows;dump(ROOT/'fault_results.json',results)
                print('FAULT_COHORT',fault,json.dumps({k:v for k,v in r.items() if k!='cases'}),flush=True)
    finally:x.c.close()


if __name__=='__main__':main()
