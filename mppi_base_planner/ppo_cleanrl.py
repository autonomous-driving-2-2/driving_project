"""예전 위치의 PPO 진입점 (mppi_base_planner/rl_grid/*.sh 가 여기서 부름).
controller/learned/ppo_cleanrl.py 를 예전 기본 보상 (--reward raceline = 레이스라인 진행) 으로 실행한다.
--reward 를 주면 그 값을 쓴다."""
import runpy
import sys
from pathlib import Path

LEARNED = Path(__file__).resolve().parents[1] / "controller" / "learned"
if not any(x == "--reward" or x.startswith("--reward=") for x in sys.argv[1:]):
    sys.argv[1:1] = ["--reward", "raceline"]
sys.path.insert(0, str(LEARNED))
runpy.run_path(str(LEARNED / "ppo_cleanrl.py"), run_name="__main__")
