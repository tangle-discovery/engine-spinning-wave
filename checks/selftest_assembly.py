"""Known answers for the column test: boxes and pins whose clash distance is known."""
import numpy as np
from asm.core import *
from common import *
def P(id,m): q=m.to_mesh(); v=np.asarray(q.vert_properties)[:,:3].astype(np.float32); return dict(id=id,v=v,f=np.asarray(q.tri_verts).astype(np.int32),bbox=list(m.bounding_box()),volume=m.volume(),inst=None,module='t',name=id)
pin=cyl(2.5,0,20); plate=ring(2.5,20,5,10); lid=cyl(8,40,45); near=box(4,4,4,0,(4.2,0,30)); tight=ring(2.4,20,12,14)
s=Scene([P('pin',pin),P('plate',plate),P('lid',lid),P('near',near),P('tight',tight),P('wedge',box(4,4,4,0,(4.55,0,30)))]); ok=[]
def t(nm,got,want): ok.append(got==want); print('ok  ' if got==want else 'FAIL',nm,got)
t('pin down past a plate it fits', sc if (sc:=sorted(s.ids[k] for k in s.blockers([0],(0,0,-1),[1]))) else [], [])
t('pin up: lid in the way, plate not', sorted(s.ids[k] for k in s.blockers([0],(0,0,1),[1,2])), ['lid'])
t('box biting 0.3 mm into the path is seen', sorted(s.ids[k] for k in s.blockers([0],(0,0,1),[3])), ['near'])
t('box 0.05 mm outside the path is not', sorted(s.ids[k] for k in s.blockers([0],(0,0,1),[5])), [])
t('bore 0.1 mm too small is seen', sorted(s.ids[k] for k in s.blockers([0],(0,0,1),[4])), ['tight'])
h=s.leg([0],(0,0,1),60,[1,2]); t('first contact with the lid after 20 mm', round(h[2][1]) if 2 in h else None, 20)
t('19 mm up is free', list(s.leg([0],(0,0,1),19,[1,2])), []); t('22 mm up is not', list(s.leg([0],(0,0,1),22,[1,2])), [2])
t('up 5, then sideways under the lid: plate in the way', sorted(s.ids[k] for k in s.blockers([0],(1,0,0),[1,2],offset=np.array([0,0,5.]))), ['plate'])
t('up 12, then sideways: free', sorted(s.ids[k] for k in s.blockers([0],(1,0,0),[1,2],offset=np.array([0,0,12.]))), [])
print('PASS' if all(ok) else 'FAIL'); import sys; sys.exit(not all(ok))
