"""Development-only component comparisons; never used as held-out evidence."""
import json,time
import numpy as np
import search_dynamic_racing as experiment
from search_hybrid_racing import ROOT,PLAN,dump,summary
from lidar_dynamic_guard import DynamicGuard
from paths import load_selection


class AblationGuard(DynamicGuard):
    def command(self,scan,speed,yaw_rate,main,tln):
        ablation=self.config['ablation']
        if ablation=='without_guard':
            start=time.perf_counter();self.observe(speed,yaw_rate)
            self.last_info={'choice':'unguarded_boosted_main','ablation':ablation}
            self.latencies.append((time.perf_counter()-start)*1000)
            return main[0],min(10.,main[1]*self.config['boost'])
        if ablation=='without_tln':tln=tuple(main)
        return super().command(scan,speed,yaw_rate,main,tln)


def main():
    selected=load_selection()['selected_config']
    configs=[]
    for ablation in ['without_guard','without_boost','without_tln']:
        cfg={**selected,'name':selected['name']+'_'+ablation,'ablation':ablation}
        if ablation=='without_boost':cfg['boost']=1.
        configs.append(cfg)
    dump(ROOT/'ablation_protocol.json',{'split':'development only','seeds':PLAN['development_seeds'],'configs':configs,
         'selection_influence':False,'without_tln':'replace every TLN proposal and steering preference with the main proposal; other guard mechanics identical'})
    experiment.DynamicGuard=AblationGuard;x=experiment.DynamicExperiment()
    try:
        seeds=PLAN['development_seeds'];baseline=[x.run({'name':'baseline','family':'main'},s,'development') for s in seeds]
        results=[]
        for cfg in configs:
            cases=[x.run(cfg,s,'ablation_development') for s in seeds]
            r=summary(cfg,cases,baseline);results.append(r);dump(ROOT/'ablation_results.json',results)
            print('ABLATION',json.dumps({k:v for k,v in r.items() if k!='cases'}),flush=True)
    finally:x.c.close()


if __name__=='__main__':main()
