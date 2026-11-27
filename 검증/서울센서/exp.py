import json,os,math,numpy as np,random
from sklearn.ensemble import HistGradientBoostingRegressor
S=os.path.dirname(os.path.abspath(__file__))
def feels(T,RH):
    Tw=T*math.atan(0.151977*(RH+8.313659)**0.5)+math.atan(T+RH)-math.atan(RH-1.67633)+0.00391838*RH**1.5*math.atan(0.023101*RH)-4.686035
    return -0.2442+0.55399*Tw+0.45535*T-0.0022*Tw*Tw+0.00278*Tw*T+3.0
wk=json.load(open(os.path.join(S,"wk.json"))); lf=json.load(open(os.path.join(S,"lst_feat.json")))
A={}
for r in json.load(open(os.path.join(S,"a108.json"),encoding="utf-8")):
    try: A[r["tm"][:13]]=dict(ta=float(r["ta"]),hm=float(r["hm"]),ws=float(r["ws"] or 0),icsr=float(r["icsr"] or 0),ca=float(r["dc10Tca"] or 0))
    except: pass
hours=sorted(A)
# 센서 정리
sens={}
for sn,d in wk.items():
    if sn not in lf or lf[sn][2] is None: continue
    v={h:feels(*d[h]) for h in d if h in A and -10<d[h][0]<50 and 5<=d[h][1]<=100}
    if len(v)>=200: sens[sn]=v
print("시험 센서",len(sens),"시간",len(hours))
# 품질: 같은 시각 전체 중앙값과 5℃ 넘게 벌어지는 값 제거
med={h:np.median([v[h] for v in sens.values() if h in v]) for h in hours}
for v in sens.values():
    for h in list(v):
        if abs(v[h]-med[h])>6: del v[h]
names=list(sens); lat=np.array([lf[n][0] for n in names]); lon=np.array([lf[n][1] for n in names]); lst=np.array([lf[n][2] for n in names])
def pick_refs(k,seed):
    rng=random.Random(seed); g=[]
    la=np.linspace(lat.min(),lat.max(),6); lo=np.linspace(lon.min(),lon.max(),7)
    pts=[(a,b) for a in la for b in lo]; rng.shuffle(pts)
    chosen=[]
    for a,b in pts:
        d=(lat-a)**2+((lon-b)*0.8)**2; i=int(np.argmin(d))
        if d[i]<0.0004 and i not in chosen: chosen.append(i)
        if len(chosen)>=k: break
    return chosen
def run(k,seed):
    R=pick_refs(k,seed); T=[i for i in range(len(names)) if i not in R]
    def dist(i,j): return math.hypot((lat[i]-lat[j])*111,(lon[i]-lon[j])*88.4)
    W={i:np.array([1/max(dist(i,j),0.2)**2 for j in R]) for i in range(len(names))}
    def idw(i,h,arr):
        vals=np.array([arr[j].get(h,np.nan) for j in R]); m=~np.isnan(vals)
        return float((vals[m]*W[i][m]).sum()/W[i][m].sum()) if m.any() else np.nan
    sensd=[sens[n] for n in names]
    lstidw={i:float((lst[R]*W[i]).sum()/W[i].sum()) for i in range(len(names))}
    def feat(i,h):
        a=A[h]; return [a["ta"],a["hm"],a["ws"],a["icsr"],a["ca"],int(h[11:13]),lst[i]-lstidw[i],lst[i]]
    # 학습: 참조 센서끼리 leave-one-out IDW 잔차
    Xtr=[];ytr=[]
    for i in R:
        R2=[j for j in R if j!=i]; w2=np.array([1/max(dist(i,j),0.2)**2 for j in R2]); l2=float((lst[R2]*w2).sum()/w2.sum())
        for h,y in sensd[i].items():
            vals=np.array([sensd[j].get(h,np.nan) for j in R2]); m=~np.isnan(vals)
            if not m.any(): continue
            base=float((vals[m]*w2[m]).sum()/w2[m].sum()); a=A[h]
            Xtr.append([a["ta"],a["hm"],a["ws"],a["icsr"],a["ca"],int(h[11:13]),lst[i]-l2,lst[i]]); ytr.append(y-base)
    mdl=HistGradientBoostingRegressor(max_iter=200,learning_rate=0.05,max_leaf_nodes=8,min_samples_leaf=40,random_state=0).fit(np.array(Xtr),np.array(ytr))
    P={"관측소":[],"IDW":[],"AI":[]};Y=[]
    for i in T:
        hs=[h for h in sensd[i]]; 
        base=[idw(i,h,sensd) for h in hs]
        X=np.array([feat(i,h) for h in hs]); corr=mdl.predict(X)
        for h,b,c in zip(hs,base,corr):
            if np.isnan(b): continue
            a=A[h]; Y.append(sensd[i][h]); P["관측소"].append(feels(a["ta"],a["hm"])); P["IDW"].append(b); P["AI"].append(b+c)
    Y=np.array(Y); res={}
    for k2,p in P.items():
        p=np.array(p); rm=float(np.sqrt(np.mean((p-Y)**2)))
        tp=int(((p>=33)&(Y>=33)).sum()); fp=int(((p>=33)&(Y<33)).sum()); fn=int(((p<33)&(Y>=33)).sum())
        res[k2]=(rm,tp,fp,fn,2*tp/(2*tp+fp+fn) if tp else 0)
    return len(R),len(T),len(Y),int((Y>=33).sum()),res
for k in (15,25):
    for seed in (1,2,3):
        nr,nt,ny,n33,res=run(k,seed)
        print(f"참조 {nr}곳 seed{seed} | 시험 {nt}곳 {ny}센서·시간, 실제 33↑ {n33}")
        for m,(rm,tp,fp,fn,f1) in res.items(): print(f"   {m}: RMSE {rm:.2f} | 놓침 {fn} 헛경보 {fp} F1 {f1:.3f}")
