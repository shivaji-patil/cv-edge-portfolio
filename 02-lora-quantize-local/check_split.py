"""Second, more sensitive overlap check across the scene split (contrast-enhanced SIFT, 5+ matches, 3%+ shared area).

scene_groups.py misses some overlaps. This lists every remaining candidate pair in results/split_check.json;
analyse_scene.py drops all test images on that list. Needs opencv-python-headless; about 20 minutes on 4 processes.
"""
import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"

import json
import time
from concurrent.futures import ProcessPoolExecutor
import cv2, numpy as np
from common import RES, load_split
def prep(p,f=False):
    im=cv2.createCLAHE(3,(8,8)).apply(cv2.imread(str(p),0)); return cv2.flip(im,1) if f else im
def feat(a):
    cv2.setNumThreads(1)
    k,d=cv2.SIFT_create(1200,contrastThreshold=0.01).detectAndCompute(prep(*a),None)
    if d is None or len(k)<4: return None
    d=np.sqrt(d/(d.sum(1,keepdims=True)+1e-7)).astype(np.float32); return np.float32([x.pt for x in k]),d
def init(i,r,f): global I,R,F; I,R,F=i,r,f; cv2.setNumThreads(1)
def run(q):
    (p,c,s),fq=q; out=[]; a=prep(p)
    for (rp,rc,rs),fs in zip(I,R):
        if rs==s or (s=="val" and rs=="test"): continue
        for fl,fr in enumerate(fs):
            if fq is None or fr is None: continue
            sim=fq[1]@fr[1].T
            top=np.argpartition(-sim,1,axis=1)[:,:2]; v=np.take_along_axis(sim,top,1); j=top[np.arange(len(top)),v.argmax(1)]
            ok=(2-2*v.max(1)).clip(0)<.7225*(2-2*v.min(1)).clip(0)
            if ok.sum()<5: continue
            x,y=fq[0][ok],fr[0][j[ok]]
            M,m=cv2.estimateAffinePartial2D(x,y,ransacReprojThreshold=3)
            if M is None or not .5<np.hypot(M[0,0],M[1,0])<2: continue
            n=len({tuple(t) for t in np.round(y[m.ravel()>0]).astype(int)})
            if n<5: continue
            b=prep(rp,fl); sz=b.shape[::-1]; k=cv2.warpAffine(np.full_like(a,255),M,sz)>250; sh=k.sum()/min(a.size,b.size)
            if sh<.03: continue
            g=lambda z:cv2.GaussianBlur(z,(0,0),1.5)
            u,w=cv2.warpAffine(g(a),M,sz)[k].astype(float),g(b)[k].astype(float)
            cc=np.corrcoef(u,w)[0,1] if u.std()>0 and w.std()>0 else 0
            if n>=8 or cc>=.35: out.append([p.name,s,rp.name,rs,n,round(float(cc),3),round(float(sh),3),fl,M.tolist()])
    return out
if __name__=="__main__":
    t=time.time(); I=[(p,c,s) for s in("train","val","test") for p,c in load_split(s,"scene")]
    with ProcessPoolExecutor(4) as e:
        A=list(e.map(feat,[(x[0],False) for x in I])); B=list(e.map(feat,[(x[0],True) for x in I]))
    few=[(x[0].name,x[2]) for x,f in zip(I,A) if f is None or len(f[0])<30]; print("few keypoints:",few)
    Q=[(x,f) for x,f in zip(I,A) if x[2]!="train"]
    with ProcessPoolExecutor(4,initializer=init,initargs=(I,list(zip(A,B)),None)) as e: H=[h for r in e.map(run,Q,chunksize=2) for h in r]
    (RES / "split_check.json").write_text(json.dumps(H))
    H.sort(key=lambda h:-h[5]*min(h[4],30)); print(len(H),"candidates",round(time.time()-t),"s")
    for h in H[:50]: print(h[:8])
