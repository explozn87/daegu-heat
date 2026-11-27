import os
exec(open(os.path.join(os.path.dirname(os.path.abspath(__file__)),"exp.py"),encoding="utf-8").read().split("def run(k,seed):")[0])
f2=json.load(open(os.path.join(S,"feat2.json"))); reg=json.load(open(os.path.join(S,"region.json")))
cats=sorted(set(reg.values()))
days=sorted({h[:10] for h in hours}); split="2026-07-23"   # 학습 7/13~22, 시험 7/23~26
print("시험 시작",split)
rows_tr=[];rows_te=[]
for i,n in enumerate(names):
    if i%4!=2: continue
    v=sens[n]; d=f2.get(n,{})
    pf=[d.get(k) if d.get(k) is not None else np.nan for k in ["lst3","lst11","lst31","ndvi3","ndvi11","ndvi31"]]
    off={hr:[] for hr in range(24)}
    for h,y in v.items():
        if h<split: a=A[h]; off[int(h[11:13])].append(y-feels(a["ta"],a["hm"]))
    if sum(len(x) for x in off.values())<100: continue
    hoff={hr:(np.mean(x) if x else np.nan) for hr,x in off.items()}
    allo=np.nanmean([o for x in off.values() for o in x])
    # 맑은날/흐린날 편차는 규칙이 모르는 것
    for h,y in v.items():
        a=A[h]; hr=int(h[11:13]); st=feels(a["ta"],a["hm"]); ho=hoff[hr] if not np.isnan(hoff[hr]) else allo
        rule=st+ho
        f=[a["ta"],a["hm"],a["ws"],a["icsr"],a["ca"],hr,ho,allo,cats.index(reg.get(n,"residential_area")),*pf]
        (rows_tr if h<split else rows_te).append((y,rule,st,f))
def arr(rs): return (np.array([r[0] for r in rs],dtype="float32"),np.array([r[1] for r in rs],dtype="float32"),np.array([r[2] for r in rs],dtype="float32"),np.array([r[3] for r in rs],dtype="float32"))
Ytr,Rtr,Str,Xtr=arr(rows_tr); Yte,Rte,Ste,Xte=arr(rows_te)
del rows_tr,rows_te
m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=300,l2_regularization=1.0,categorical_features=[8],random_state=0).fit(Xtr,Ytr-Rtr)
P=Rte+m.predict(Xte)
def score(p,name):
    rm=float(np.sqrt(np.mean((p-Yte)**2))); tp=int(((p>=33)&(Yte>=33)).sum()); fp=int(((p>=33)&(Yte<33)).sum()); fn=int(((p<33)&(Yte>=33)).sum())
    aft=(Xte[:,5]>=13)&(Xte[:,5]<=16); ra=float(np.sqrt(np.mean((p[aft]-Yte[aft])**2)))
    print(f"  {name}: RMSE {rm:.2f} | 오후 {ra:.2f} | 놓침 {fn} 헛경보 {fp} F1 {2*tp/(2*tp+fp+fn):.3f}")
print("학습",len(Ytr),"시험",len(Yte),"실제33↑",int((Yte>=33).sum()))
score(Ste,"관측소 값"); score(Rte,"규칙: 관측소+센서별 시각 평균차(10일 계측)"); score(P,"AI: 규칙+일사·바람·구름·장소 상호작용")
