import json,glob,sys,numpy as np
T=sys.argv[1]; ev={"obstacle":0,"wall":0,"stuck":0}; laps=[]; nl=0
for f in sorted(glob.glob(f'runs/rl/eval/{T}/s*.json')):
    d=json.load(open(f)); s=d["summary"]
    for k in ev: ev[k]+=s[k]
    laps.append(s["mean_clean_lap_s"]); nl+=s["laps"]
print(f'{T}: clean lap mean {np.mean(laps):.2f}s | laps {nl} | obstacle {ev["obstacle"]} wall {ev["wall"]} stuck {ev["stuck"]} | fail {sum(ev.values())}')
