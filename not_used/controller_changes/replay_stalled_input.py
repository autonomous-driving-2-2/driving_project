import json,subprocess
from pathlib import Path
import yaml
from PIL import Image
d=json.load(open('/tmp/stopped_input.json'))
d['pose'][3]=max(0.,d['pose'][3])
root=Path('/home/misys/team_pp_test')
mp=root/'stack_master/maps/berlin/berlin.yaml'
y=yaml.safe_load(mp.read_text()); im=Image.open(mp.parent/y['image']).convert('L')
with open('/tmp/grid.txt','w') as f:
    f.write(f'{im.width} {im.height} {y["resolution"]} {y["origin"][0]} {y["origin"][1]}\n')
    for row in range(im.height-1,-1,-1):
        f.write(' '.join('0' if (1-im.getpixel((x,row))/255)>=y['free_thresh'] or x in (0,im.width-1) or row in (0,im.height-1) else '1000000' for x in range(im.width))+'\n')
def init(v): return '{'+','.join(init(x) if isinstance(x,list) else str(x) for x in v)+'}'
src='''#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <random>
#include <vector>
#include <memory>
#include <iostream>
#include <fstream>
#include <cassert>
#define private public
#include "mppi_tracker.hpp"
#undef private
int main(){ tracking::Settings p; p.horizon=60;p.max_speed=2.;tracking::MppiTracker tracker(p);
auto map=std::make_shared<tracking::ClearanceGrid>();std::ifstream f("/tmp/grid.txt");
f>>map->width>>map->height>>map->resolution>>map->origin_x>>map->origin_y;
map->cells.resize(map->width*map->height);for(auto& v:map->cells) f>>v;map->compute();tracker.set_map(map);
tracking::State s=STATE;
std::vector<tracking::Waypoint> path=PATH;
std::vector<tracking::Point> obstacles=OBS;
std::cout<<"initial clearance "<<tracker.distance(s,obstacles)<<" map "<<tracker.distance(s,{})<<std::endl;
for(double a:{.2,.5,1.,2.}) { std::vector<tracking::Control> u(p.horizon,{a,.4189});auto r=tracker.rollout(s,u,path,obstacles);
double min=100;for(auto x:r.prediction) min=std::min(min,tracker.distance(x,obstacles));
std::cout<<"constant acceleration "<<a<<" feasible "<<r.feasible<<" min "<<min<<" first "<<tracker.distance(r.prediction[0],obstacles)<<std::endl;}
for(int i=0;i<20;i++){auto r=tracker.solve(s,path,obstacles);assert(r.feasible && r.speed>0.05);std::cout<<i<<" feasible "<<r.feasible<<" speed "<<r.speed<<" steer "<<r.steer<<std::endl;}
for(double v:{.1,.2,.3,.5,1.})for(double steer:{-.4189,0.,.2,.4189}) {
auto state=s;std::vector<tracking::Control> u;
for(int i=0;i<p.horizon;i++){tracking::Control c{2*(v-state.speed),steer};u.push_back(c);state=tracker.step(state,c);}
auto r=tracker.rollout(s,u,path,obstacles);
if(r.feasible) std::cout<<"safe crawl "<<v<<" steer "<<steer<<" advance "<<std::hypot(state.x-s.x,state.y-s.y)<<std::endl;
}
}'''.replace('STATE',init(d['pose'])).replace('PATH',init(d['path'])).replace('OBS',init(d['obstacles']))
Path('/tmp/replay.cpp').write_text(src)
subprocess.run(['g++','-O3','-std=c++17','-I',str(root/'controller_cpp/include'),'/tmp/replay.cpp','-o','/tmp/replay'],check=True)
subprocess.run(['/tmp/replay'],check=True)
