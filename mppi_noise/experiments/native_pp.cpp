#include "pp.hpp"
#include <array>
#include <vector>

extern "C" {
void* pp_create(const double* p) {
  return new PP_Controller(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],p[9],p[10],p[11],
      true,p[12],p[13],p[14],p[15],p[16],p[17],p[18],p[19]);
}
void pp_destroy(void* value) { delete static_cast<PP_Controller*>(value); }
void pp_step(void* value,const double* pose,const double* waypoints,int count,double speed,
             const double* frenet,const double* acc,double track_length,double* out) {
  std::vector<PP_Controller::WpRow> wp(count);
  for(int i=0;i<count;++i) for(int j=0;j<8;++j) wp[i][j]=waypoints[i*8+j];
  auto result=static_cast<PP_Controller*>(value)->main_loop("StateType.GB_TRACK",
      PP_Controller::Pose3{pose[0],pose[1],pose[2]},wp,speed,std::nullopt,
      PP_Controller::Fren4{frenet[0],frenet[1],frenet[2],frenet[3]},
      std::vector<double>(acc,acc+10),track_length);
  out[0]=std::get<0>(result);out[1]=std::get<3>(result);
  out[2]=std::get<5>(result);out[3]=std::get<4>(result)[0];out[4]=std::get<4>(result)[1];
}
}
