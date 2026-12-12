"""평가 결과 요약: 폴더의 rollout/evaluate json 마다 clean 랩 비율·평균 랩타임·실패 목록,
이름이 <후보>_mu<μ>[b]_<맵> 이면 후보별 합계와 마지막 줄에 'best <후보>' (성공률, 같으면 랩타임 합).

    python3 summary.py DIR
"""
import collections
import glob
import json
import os
import re
import sys

agg = collections.defaultdict(lambda: [0, 0, []])
for f in sorted(glob.glob(os.path.join(sys.argv[1], "*.json"))):
    name = os.path.basename(f)[:-5]
    ok = tot = 0
    laps, fails = [], []
    for s in json.load(open(f))["per_seed"]:
        for lap in s["lap_records"]:
            tot += 1
            if lap["clean"]:
                ok += 1
                laps.append(lap["time"])
            else:
                fails.append((s["seed"], lap["lap"], lap["events"][0]["kind"], lap["events"][0]["s"]))
    mean = sum(laps) / max(len(laps), 1)
    print(f"{name:30s} succ {ok}/{tot} = {ok / max(tot, 1):.3f}  lap {mean:.2f}  fails {fails}")
    m = re.match(r"(.+)_mu[\d.]+b?_\w+$", name)
    if m:
        a = agg[m.group(1)]
        a[0] += ok; a[1] += tot; a[2].append(mean)
if agg:
    best = max(agg, key=lambda c: (round(agg[c][0] / agg[c][1], 9), -sum(agg[c][2])))
    for c, (ok, tot, laps) in sorted(agg.items()):
        print(f"{c:30s} total {ok}/{tot} = {ok / tot:.3f}  lap {sum(laps) / len(laps):.2f}")
    print("best", best)
