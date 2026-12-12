#include "mppi_tracker.hpp"
#include <cassert>
#include <iostream>
int main() {
  tracking::Settings settings;
  settings.samples=128;
  settings.horizon=20;
  tracking::MppiTracker tracker(settings);
  std::vector<tracking::Waypoint> straight_preview{{0,0,2},{0.5,0,2},{1,0,2},{2,0,2}};
  std::vector<tracking::Waypoint> left_arc,right_arc,tight_arc;
  for(int i=0;i<=20;++i) {
    const double a=i*0.1;
    left_arc.push_back({std::sin(a),1-std::cos(a),2});
    right_arc.push_back({std::sin(a),std::cos(a)-1,2});
    tight_arc.push_back({0.5*std::sin(2*a),0.5*(1-std::cos(2*a)),2});
  }
  const tracking::State preview_state{0,0,0,2,0};
  const double straight_l=tracker.adaptive_lookahead(preview_state,straight_preview,0.35);
  const double left_l=tracker.adaptive_lookahead(preview_state,left_arc,0.35);
  const double right_l=tracker.adaptive_lookahead(preview_state,right_arc,0.35);
  assert(std::abs(straight_l-0.9)<1e-9);
  assert(left_l<straight_l && std::abs(left_l-right_l)<1e-9);
  assert(left_l>=0.35);
  const double tight_l=tracker.adaptive_lookahead(preview_state,tight_arc,0.35);
  assert(tight_l<=left_l && tight_l>=0.35);
  std::cout<<"Lookahead straight="<<straight_l<<" left="<<left_l<<" right="<<right_l<<" tight="<<tight_l<<"\n";
  tracking::Settings racing=settings;
  racing.replan_speed=true;racing.max_speed=6;racing.lateral_acceleration=6;
  racing.acceleration=4;racing.braking=4;
  tracking::MppiTracker faster(racing);
  std::vector<tracking::Waypoint> long_path;
  for(int i=0;i<=60;++i) long_path.push_back({i*.2,0,.4});
  auto envelope=faster.speed_profile(long_path);
  assert(envelope.front().speed>5.9 && envelope.back().speed==0);
  const auto fast=faster.solve({0,0,0,1,0},long_path,{});
  assert(fast.feasible && fast.speed>.4);
  auto arc_envelope=faster.speed_profile(left_arc);
  for(const auto& w:arc_envelope) assert(w.speed<=std::sqrt(6.0)+.02);
  for(size_t i=0;i+1<envelope.size();++i)
    assert(envelope[i].speed*envelope[i].speed<=envelope[i+1].speed*envelope[i+1].speed+2*racing.braking*.2+1e-8);
  long_path[20].speed=0;
  envelope=faster.speed_profile(long_path);
  assert(envelope[20].speed==0 && envelope[19].speed<1);
  const auto explicit_stop=faster.solve({0,0,0,1,0},{{0,0,0},{1,0,0},{2,0,0}},{});
  assert(explicit_stop.feasible && explicit_stop.speed==0);
  std::cout<<"PASS controller speed override, curvature, braking, explicit stop\n";
  std::vector<tracking::Waypoint> straight{{0,0,2},{2,0,2},{5,0,2}};
  tracking::Settings near_settings=settings;near_settings.clearance_speed_gain=5;
  tracking::MppiTracker narrow_tracker(near_settings);
  std::vector<tracking::Point> side_wall;
  for(int i=-10;i<80;++i)side_wall.push_back({i*.1,.3});
  auto narrow=narrow_tracker.solve({0,0,0,1.8,0},straight,side_wall);
  assert(narrow.feasible && narrow.speed>=0 && narrow.speed<1.8);
  const auto hold=tracker.solve({0,0,0,1,0},{{0,0,0},{1,0,0},{2,0,0}},{});
  assert(hold.feasible && hold.speed==0.0);
  const auto slow=tracker.solve({0,0,0,0,0},{{0,0,.4},{1,0,.4},{2,0,.4}},{});
  assert(slow.feasible && slow.speed<=.4);
  tracker.reset();
  auto output=tracker.solve({0,0,0,1,0},straight,{});
  assert(output.feasible && output.speed>0);
  assert(std::abs(output.steer)<=settings.steer_rate*settings.dt+1e-9);
  for (const auto& state:output.prediction) {
    assert(std::isfinite(state.x) && std::isfinite(state.y));
    assert(state.speed>=0 && state.speed<=settings.max_speed);
    assert(std::abs(state.steer)<=settings.max_steer);
  }
  tracker.reset();
  auto left=tracker.solve({0,-0.3,0,1,0},straight,{});
  tracker.reset();
  auto right=tracker.solve({0,0.3,0,1,0},straight,{});
  assert(left.steer>0 && right.steer<0);
  auto blocked=tracker.solve({0,0,0,0,0},straight,{{0,0}});
  assert(!blocked.feasible);
  tracker.reset();
  auto nose=tracker.solve({0,0,0,0,0},straight,{{0.45,0.0}});
  assert(!nose.feasible);
  tracking::ClearanceGrid grid;
  grid.width=10;grid.height=10;grid.resolution=0.1;
  grid.cells.assign(100,1e6f);
  for (int row=0;row<10;++row) grid.cells[row*10]=0.0f;
  grid.compute();
  assert(grid.distance(-0.1,0.5)==0.0);
  assert(grid.distance(0.01,0.5)==0.0);
  assert(grid.distance(0.8,0.5)>grid.distance(0.4,0.5));
  assert(!tracker.solve({0,0,0,0,0},{},{}).feasible);
  std::cout<<"PASS straight, left/right correction, command bounds, obstacle rejection, TTC nose, grid clearance, empty path\n";
}
