from PIL import Image
import yaml,json,math
root='/home/misys/team_pp_test/stack_master/maps/berlin/'
y=yaml.safe_load(open(root+'berlin.yaml'));im=Image.open(root+y['image']).convert('L');ox,oy,theta=y['origin'];res=y['resolution']
d=json.load(open('/tmp/mppi_stop_v18_1.json'));hits=[];length=0.;total=0
def occupied(x,z):
    dx=x-ox;dy=z-oy
    col=math.floor((math.cos(theta)*dx+math.sin(theta)*dy)/res)
    row=im.height-1-math.floor((-math.sin(theta)*dx+math.cos(theta)*dy)/res)
    return not(0<=col<im.width and 0<=row<im.height) or 1-im.getpixel((col,row))/255>y['occupied_thresh']
for a,b in zip(d['path'],d['path'][1:]):
    seg=math.hypot(b[0]-a[0],b[1]-a[1]);n=max(1,math.ceil(seg/.02))
    for i in range(n):
        t=i/n;x=a[0]+t*(b[0]-a[0]);z=a[1]+t*(b[1]-a[1]);total+=1
        if occupied(x,z):hits.append(dict(x=x,y=z,arc_distance=length+t*seg))
    length+=seg
out=dict(sample_spacing_m=.02,samples=total,occupied_samples=len(hits),first_occupied=hits[0] if hits else None,
    occupied_waypoint_indices=[i for i,p in enumerate(d['path']) if occupied(p[0],p[1])],
    note='Raw PNG occupancy, not inflated controller clearance; saved stopped snapshot, not all planner outputs.')
json.dump(out,open('/tmp/path_map_evidence.json','w'),indent=2);print(json.dumps(out,indent=2))
