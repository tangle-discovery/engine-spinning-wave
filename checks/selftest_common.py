from common import *
import time
t=time.time()
def chk(n,m): d=m.decompose(); assert len(d)==1 and m.volume()>0, n; print(f"{n:8s} {str(m.status()):16s} vol={m.volume():9.1f} tri={m.num_tri()}")
chk('bolt',bolt(5,20,'twelve')); chk('hex',bolt(5,20)); chk('sock',bolt(5,20,'socket',True)); chk('nut',nut(5)); chk('fl',flange(24,6,True)); chk('weld',weld_bead(14)); chk('bel',bellows(12,5,6,5)); chk('fit',tube_fitting(6)); chk('clip',p_clip(8)); chk('box',box(10,20,30,1))
c=path([(0,0,0),(0,0,60),(50,0,60),(50,40,90)],20); chk('tube',tube(c,8,6.5)); C,r=scroll(128,180,16,8,-50); chk('scroll',tube(C,r,r-2)); chk('torus',torus(100,8,0,6))
print(cyl(10,0,5).num_tri(), 'expect', 4*nseg(10)-4)
print(flange_size(24)); print('seconds',round(time.time()-t,2))
print('bolt in nut: overlap',round((bolt(5,20)^nut(5).translate((0,0,-5))).volume(),4),'gap',bolt(5,20).min_gap(nut(5).translate((0,0,-5)),1))
p=dict(pos=(10,20,30),dir=(0,-1,0),bore=24); a=port_flange(p); J=port_joint('x','X',p); M=[solid_of(q) for q in J]
print('owner half vs others', max((a^m).volume() for m in M), [round(a.min_gap(m,5),4) for m in M[:4]])
import itertools; print('inside joint', max((x^y).volume() for x,y in itertools.combinations(M,2)))
