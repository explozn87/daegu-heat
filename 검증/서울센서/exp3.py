exec(open(__file__.replace("exp3.py","exp.py"),encoding="utf-8").read().split("def run(k,seed):")[0])
from sklearn.cluster import KMeans
f2=json.load(open(os.path.join(S,"feat2.json"))); reg=json.load(open(os.path.join(S,"region.json")))
cats=sorted(set(reg.values()))
def stat(n):
    d=f2.get(n,{}); return [d.get(k) if d.get(k) is not None else np.nan for k in ["lst3","lst11","lst31","ndvi3","ndvi11","ndvi31"]]
STAT=np.array([stat(n) for n in names]); CAT=np.array([cats.index(reg.get(n,"residential_area")) for n in names])
R=pick_refs(24,1); Rs=set(R)
def dist(i,j): return math.hypot((lat[i]-lat[j])*111,(lon[i]-lon[j])*88.4)
sensd=[sens[n] for n in names]
W={i:np.array([1/max(dist(i,j),0.2)**2 for j in R]) for i in range(len(names))}
def widw(i,arr): 
    m=~np.isnan(arr[R]); return float((arr[R][m]*W[i][m]).sum()/W[i][m].sum()) if m.any() else np.nan
SD=np.array([[s[k]-widw(i,STAT[:,k]) for k in range(6)] for i,s in enumerate(STAT)])
dmin=np.array([min(dist(i,j) for j in R if j!=i) for i in range(len(names))])
rows=[]
for i in range(len(names)):
    if i in Rs: continue
    for h,y in sensd[i].items():
        if int(h[11:13])%3!=0 and not 12<=int(h[11:13])<=16: continue
        vals=np.array([sensd[j].get(h,np.nan) for j in R]); m=~np.isnan(vals)
        if not m.any(): continue
        base=float((vals[m]*W[i][m]).sum()/W[i][m].sum()); a=A[h]; hr=int(h[11:13])
        rows.append((i,h,y,base,[a["ta"],a["hm"],a["ws"],a["icsr"],a["ca"],hr,dmin[i],CAT[i],*STAT[i],*SD[i],base-feels(a["ta"],a["hm"])]))
idx=np.array([r[0] for r in rows]); Y=np.array([r[2] for r in rows]); B=np.array([r[3] for r in rows]); X=np.array([r[4] for r in rows],dtype='float32')
ST=np.array([feels(A[r[1]]["ta"],A[r[1]]["hm"]) for r in rows])
km=KMeans(n_clusters=6,n_init=5,random_state=0).fit(np.c_[lat,lon*0.8]); blk=km.labels_[idx]
P=np.zeros_like(Y); P2=np.zeros_like(Y)
for b in range(6):
    tr=blk!=b; te=blk==b
    m=HistGradientBoostingRegressor(max_iter=400,learning_rate=0.05,max_leaf_nodes=31,min_samples_leaf=300,l2_regularization=1.0,categorical_features=[7],random_state=0).fit(X[tr],Y[tr]-B[tr])
    P[te]=B[te]+m.predict(X[te])
def score(p,name):
    rm=float(np.sqrt(np.mean((p-Y)**2))); tp=int(((p>=33)&(Y>=33)).sum()); fp=int(((p>=33)&(Y<33)).sum()); fn=int(((p<33)&(Y>=33)).sum())
    aft=np.array([13<=int(r[1][11:13])<=16 for r in rows]); ra=float(np.sqrt(np.mean((p[aft]-Y[aft])**2)))
    print(f"  {name}: RMSE {rm:.2f} | 오후 {ra:.2f} | 놓침 {fn} 헛경보 {fp} F1 {2*tp/(2*tp+fp+fn):.3f}")
print("시험",len(set(idx)),"센서",len(Y),"센서·시간, 실제 33↑",int((Y>=33).sum()))
score(ST,"관측소 값"); score(B,"IDW 24곳"); score(P,"AI v2(장소유형+녹지+다중반경 표면온도)")
