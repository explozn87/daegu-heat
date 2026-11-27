import os,sys
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"exp.py"),encoding="utf-8").read().split("def run(k,seed):")[0])
K=int(sys.argv[1])
fc=json.load(open(os.path.join(S,"fc108.json"))); F={}
for t,T,RH,ws,sw,cc in zip(fc["time"],fc["temperature_2m"],fc["relative_humidity_2m"],fc["wind_speed_10m"],fc["shortwave_radiation"],fc["cloud_cover"]):
    if None not in (T,RH,ws,sw,cc): F[t.replace("T"," ")[:13]]=dict(ta=T,hm=RH,ws=ws/3.6,sw=sw,ca=cc)
# 관측소 예보 보정(학습기간: 관측 vs 예보, 시각별 평균 기온·습도 편차)
split="2026-07-23"
bt={hr:[] for hr in range(24)}; bh={hr:[] for hr in range(24)}
for h in F:
    if h<split and h in A: bt[int(h[11:13])].append(A[h]["ta"]-F[h]["ta"]); bh[int(h[11:13])].append(A[h]["hm"]-F[h]["hm"])
bt={k:np.mean(v) for k,v in bt.items()}; bh={k:np.mean(v) for k,v in bh.items()}
f2=json.load(open(os.path.join(S,"feat2.json"))); reg=json.load(open(os.path.join(S,"region.json"))); cats=sorted(set(reg.values()))
tr=[];te=[];RAW=[]
for i,n in enumerate(names):
    if i%4!=K: continue
    v={h:y for h,y in sens[n].items() if h in F}; d=f2.get(n,{})
    pf=[d.get(k) if d.get(k) is not None else np.nan for k in ["lst3","lst11","lst31","ndvi3","ndvi11","ndvi31"]]
    off={hr:[] for hr in range(24)}
    for h,y in v.items():
        if h<split: a=A[h]; off[int(h[11:13])].append(y-feels(a["ta"],a["hm"]))
    if sum(len(x) for x in off.values())<100: continue
    allo=np.nanmean([o for x in off.values() for o in x]); hoff={hr:(np.mean(x) if x else allo) for hr,x in off.items()}
    c=cats.index(reg.get(n,"residential_area"))
    for h,y in v.items():
        hr=int(h[11:13])
        if h<split:
            a=A[h]; st=feels(a["ta"],a["hm"]); tr.append((y,st+hoff[hr],[a["ta"],a["hm"],a["ws"],a["icsr"],a["ca"],hr,hoff[hr],allo,c,*pf]))
        else:
            f=F[h]; ta=f["ta"]+bt[hr]; hm=min(100,max(5,f["hm"]+bh[hr])); st=feels(ta,hm)
            # 예보 일사 W/m2 → MJ/m2/h, 구름 % → 10분위
            RAW.append(feels(f['ta'],f['hm'])); te.append((y,st+hoff[hr],[ta,hm,f["ws"],f["sw"]*0.0036,f["ca"]/10,hr,hoff[hr],allo,c,*pf]))
def arr(rs): return [np.array([r[k] for r in rs],dtype="float32") for k in range(3)]
Ytr,Rtr,Xtr=arr(tr); Yte,Rte,Xte=arr(te)
m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=300,l2_regularization=1.0,categorical_features=[8],random_state=0).fit(Xtr,Ytr-Rtr)
P=Rte+m.predict(Xte); aft=(Xte[:,5]>=13)&(Xte[:,5]<=16)
RAWa=np.array(RAW,dtype="float32")
for nm,p in (("현행(예보 그대로)",RAWa),("규칙(보정예보+센서 시각차)",Rte),("AI(관측으로 학습, 예보로 예측)",P)):
    rm=float(np.sqrt(np.mean((p-Yte)**2))); ra=float(np.sqrt(np.mean((p[aft]-Yte[aft])**2)))
    tp=int(((p>=33)&(Yte>=33)).sum()); fp=int(((p>=33)&(Yte<33)).sum()); fn=int(((p<33)&(Yte>=33)).sum())
    print(f"K{K} {nm}: RMSE {rm:.3f} 오후 {ra:.3f} 놓침 {fn}/{int((Yte>=33).sum())} 헛경보 {fp} F1 {2*tp/(2*tp+fp+fn) if tp else 0:.3f}")
