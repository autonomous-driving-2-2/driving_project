"""Export all runs, including failures; do not report partial laps as a full run."""
import argparse
import csv
import json
from pathlib import Path


def summarize(rows):
    result=[]
    for row in rows:
        config=row['config']
        complete=row['termination']=='completed' and row['completed_laps']==row['lap_target']
        result.append({
            'profile':config['profile'], 'method':config['method'], 'K':config['K'],
            'seed':row['seed'], 'requested_obstacles':row['requested_obstacles'],
            'actual_obstacles_per_lap':json.dumps(row['actual_obstacles_per_lap']),
            'lap_target':row['lap_target'], 'completed_laps':row['completed_laps'],
            'termination':row['termination'], 'elapsed_sim_s':row['elapsed_sim_s'],
            'target_run_complete':complete,
            'full_run_mean_lap_s':row['mean_lap_s'] if complete else None,
            'partial_clean_lap_mean_s':row['mean_lap_s'], 'best_clean_lap_s':row['best_lap_s'],
            'command_steer_rms_rad':row['steer_rms_rad'],
            'command_steer_rate_rms_rad_s':row['steer_rate_rms_rad_s'],
            'command_steer_rate_p95_rad_s':row['steer_rate_p95_rad_s'],
            'command_steer_tv_per_m':row['steer_total_variation_per_m'],
            'global_raceline_offset_rms_m':row.get('global_raceline_offset_rms_m'),
            'planning_p95_ms':row['planning_ms']['p95'],
            'ess_normalized_mean':row['ess_normalized_mean'],
            'cost_constraint_pass_fraction':row['cost_constraint_pass_fraction'],
        })
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('summaries',nargs='+',type=Path)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    rows=[]
    for source in args.summaries:
        rows.extend(json.loads(source.read_text()))
    records=summarize(rows)
    if not records:raise ValueError('No runs to export')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('w',newline='',encoding='utf-8') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader();writer.writerows(records)
    complete=sum(record['target_run_complete'] for record in records)
    print(f'Exported {len(records)} cases; {complete} reached the requested lap target.')
    print('Partial clean-lap means are separate. Steering values cover different trajectories and are not paired improvement estimates.')


if __name__=='__main__':main()
