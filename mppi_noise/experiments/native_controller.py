"""ctypes connection to the actual C++ PP class, using the main ROS waypoint conversion."""
import ctypes
import importlib.util
from pathlib import Path

import numpy as np
import yaml

HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('team_cpp_pp_port',HERE.parents[1]/'mppi_base_planner/cpp_pure_pursuit.py')
port=importlib.util.module_from_spec(spec)
import sys
sys.modules[spec.name]=port;spec.loader.exec_module(port)
waypoints=port.local_waypoints


class NativePP:
    def __init__(self,library,params):
        self.lib=ctypes.CDLL(str(library));array=np.ctypeslib.ndpointer(dtype=np.float64,ndim=1,flags='C_CONTIGUOUS')
        self.lib.pp_create.argtypes=[array];self.lib.pp_create.restype=ctypes.c_void_p
        self.lib.pp_step.argtypes=[ctypes.c_void_p,array,array,ctypes.c_int,ctypes.c_double,array,array,ctypes.c_double,array]
        self.lib.pp_destroy.argtypes=[ctypes.c_void_p]
        p=yaml.safe_load(Path(params).read_text())['controller']['ros__parameters']
        names=['t_clip_min','t_clip_max','m_l1','q_l1','speed_lookahead','lat_err_coeff','acc_scaler_for_steer','dec_scaler_for_steer','start_scale_speed','end_scale_speed','downscale_factor','speed_lookahead_for_steer','trailing_gap','trailing_p_gain','trailing_i_gain','trailing_d_gain','blind_trailing_speed','trailing_to_gbtrack_speed_scale']
        values=np.array([p[n] for n in names]+[40.,.3302],np.float64)
        self.instance=self.lib.pp_create(values)

    def step(self,pose,wp,speed,frenet,acc,length):
        out=np.zeros(5,np.float64)
        self.lib.pp_step(self.instance,np.asarray(pose,np.float64),np.asarray(wp,np.float64).ravel(),len(wp),float(speed),np.asarray(frenet,np.float64),np.asarray(acc,np.float64),float(length),out)
        if not np.isfinite(out).all():raise ValueError('Nonfinite C++ control output')
        return out[:2]

    def close(self):
        if self.instance:self.lib.pp_destroy(self.instance);self.instance=None
