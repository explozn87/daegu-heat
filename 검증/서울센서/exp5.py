import os,sys
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"exp.py"),encoding="utf-8").read().split("def run(k,seed):")[0])
K=int(sys.argv[1])
fc=json.load(open(os.path.join(S,"fc108.json")))
F={}
for t,T,RH,ws,sw,cc in zip(fc["time"],fc["temperature_2m"],fc["relative_humidity_2m"],fc["wind_speed_10m"],fc["shortwave_radiation"],fc["cloud_cover"]):
    if None in (T,RH,ws,sw,cc): continue
    F[t.replace("T"," ")[:13]]=dict(ta=T,hm=RH,ws=ws/3.6,sw=sw,ca=cc)
f2=json.load(open(os.path.join(S,"feat2.json"))); reg=json.load(open(os.path.join(S,"region.json"))); cats=sorted(set(reg.values()))
split="2026-07-23"; tr=[];te=[]
for i,n in enumerate(names):
    if i%4!=K: continue
    v={h:y for h,y in sens[n].items() if h in F}; d=f2.get(n,{})
    pf=[d.get(k) if d.get(k) is not None else np.nan for k in ["lst3","lst11","lst31","ndvi3","ndvi11","ndvi31"]]
    off={hr:[] for hr in range(24)}
    for h,y in v.items():
        if h<split: f=F[h]; off[int(h[11:13])].append(y-feels(f["ta"],f["hm"]))
    if sum(len(x) for x in off.values())<100: continue
    allo=np.nanmean([o for x in off.values() for o in x]); hoff={hr:(np.mean(x) if x else allo) for hr,x in off.items()}
    for h,y in v.items():
        f=F[h]; hr=int(h[11:13]); fs=feels(f["ta"],f["hm"]); rule=fs+hoff[hr]
        (tr if h<split else te).append((y,rule,fs,[f["ta"],f["hm"],f["ws"],f["sw"],f["ca"],hr,hoff[hr],allo,cats.index(reg.get(n,"residential_area")),*pf]))
def arr(rs): return [np.array([r[k] for r in rs],dtype="float32") for k in range(4)]
Ytr,Rtr,Ftr,Xtr=arr(tr); Yte,Rte,Fte,Xte=arr(te)
m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=300,l2_regularization=1.0,categorical_features=[8],random_state=0).fit(Xtr,Ytr-Rtr)
P=Rte+m.predict(Xte)
aft=(Xte[:,5]>=13)&(Xte[:,5]<=16)
for nm,p in (("예보 값 그대로",Fte),("규칙 예보+센서별 시각 평균차",Rte),("AI",P)):
    rm=float(np.sqrt(np.mean((p-Yte)**2))); ra=float(np.sqrt(np.mean((p[aft]-Yte[aft])**2)))
    tp=int(((p>=33)&(Yte>=33)).sum()); fp=int(((p>=33)&(Yte<33)).sum()); fn=int(((p<33)&(Yte>=33)).sum())
    print(f"K{K} {nm}: n={len(Yte)} 실제33↑ {int((Yte>=33).sum())} RMSE {rm:.3f} 오후 {ra:.3f} 놓침 {fn} 헛경보 {fp} F1 {2*tp/(2*tp+fp+fn) if tp else 0:.3f}")
