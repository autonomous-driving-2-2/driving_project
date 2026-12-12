import json,yaml,csv,numpy as np
from PIL import Image
import matplotlib;matplotlib.use('Agg')
import matplotlib.pyplot as plt
root='/home/misys/team_pp_test/stack_master/maps/berlin/'
y=yaml.safe_load(open(root+'berlin.yaml'));im=np.asarray(Image.open(root+y['image']).convert('L'))
d=json.load(open('/tmp/mppi_stop_v18_1.json'));p=np.array(d['path']);o=np.array(d['obstacles']);s=d['pose']
fig,ax=plt.subplots(figsize=(9,7));ox,oy,_=y['origin'];r=y['resolution']
ax.imshow(im,cmap='gray',origin='upper',extent=[ox,ox+im.shape[1]*r,oy,oy+im.shape[0]*r],vmin=0,vmax=255)
ax.plot(p[:,0],p[:,1],'o-',label='Planner path');ax.scatter(o[:,0],o[:,1],s=3,c='r',label='Lidar')
xy=np.array([[float(row['x']),float(row['y'])] for row in csv.DictReader(open('/home/misys/team_pp_test/controller_trials/mppi_berlin_v18/telemetry.csv'))])
ax.plot(xy[:,0],xy[:,1],c='orange',lw=1,label='Vehicle trace')
ax.arrow(s[0],s[1],.5*np.cos(s[2]),.5*np.sin(s[2]),width=.025,color='green');ax.scatter(s[0],s[1],c='green')
ax.set_xlim(-3.5,1.5);ax.set_ylim(-4.5,-.5);ax.set_aspect('equal');ax.legend();ax.grid(alpha=.2);fig.savefig('/tmp/stall.png',dpi=140)
