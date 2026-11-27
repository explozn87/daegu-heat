import csv,json,os,sys,math,numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor
D=os.path.dirname(os.path.abspath(__file__))
def feels(T,RH):
    Tw=T*math.atan(0.151977*(RH+8.313659)**0.5)+math.atan(T+RH)-math.atan(RH-1.67633)+0.00391838*RH**1.5*math.atan(0.023101*RH)-4.686035
    return -0.2442+0.55399*Tw+0.45535*T-0.0022*Tw*Tw+0.00278*Tw*T+3.0
def f(x):
    try: return float(x)
    except: return np.nan
A={}
for y in (2024,2025,2026):
    for r in json.load(open(os.path.join(D,f"asos143_{y}.json"),encoding="utf-8")):
        A[r["tm"]]=r
K={}
for r in csv.DictReader(open(os.path.join(D,"rktn.csv"))):
    v=r["valid"]
    if v[14:16]=="00" and r["tmpc"]!="M" and r["relh"]!="M": K[v]=(float(r["tmpc"]),float(r["relh"]))
rows=[]
for t,r in A.items():
    if t not in K: continue
    ta,hm=f(r["ta"]),f(r["hm"])
    if np.isnan(ta) or np.isnan(hm): continue
    fs=feels(ta,hm); fk=feels(*K[t])
    wd=f(r["wd"]); 
    x=[ta,hm,fs,f(r["ws"]),math.sin(math.radians(wd)) if not np.isnan(wd) else np.nan,math.cos(math.radians(wd)) if not np.isnan(wd) else np.nan,f(r["ss"]),f(r["icsr"]),f(r["dc10Tca"]),f(r["ts"]),int(t[11:13]),int(t[5:7])]
    rows.append((t,fs,fk,x))
rows.sort()
def run(name,tr,te):
    Xtr=np.array([r[3] for r in tr]);ytr=np.array([r[2]-r[1] for r in tr])
    Xte=np.array([r[3] for r in te]);fs=np.array([r[1] for r in te]);fk=np.array([r[2] for r in te])
    hrs=np.array([x[10] for x in Xte]); hrtr=np.array([x[10] for x in Xtr])
    off=ytr.mean(); hoff={h:ytr[hrtr==h].mean() for h in range(24)}
    m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,random_state=0).fit(Xtr,ytr)
    preds={"규칙1 관측소 값 그대로":fs,"규칙2 관측소+평균차":fs+off,"규칙3 관측소+시각별 평균차":fs+np.array([hoff[h] for h in hrs]),"AI(관측소 기상요소 학습)":fs+m.predict(Xte)}
    print(f"\n[{name}] 학습 {len(tr)}시간 / 시험 {len(te)}시간, 실제 33℃↑ {int((fk>=33).sum())}시간")
    for k,p in preds.items():
        rm=float(np.sqrt(np.mean((p-fk)**2))); tp=int(((p>=33)&(fk>=33)).sum()); fp=int(((p>=33)&(fk<33)).sum()); fn=int(((p<33)&(fk>=33)).sum())
        f1=2*tp/(2*tp+fp+fn) if tp else 0
        print(f"  {k}: 오차 RMSE {rm:.2f}℃ | 33℃↑ 예측 {tp+fp}시간, 놓침 {fn}, 헛경보 {fp}, F1 {f1:.2f}")
run("A. 2024~25 학습 → 2026 시험",[r for r in rows if r[0]<"2026"],[r for r in rows if r[0]>="2026"])
run("B. 계측 한 달(2026-06) → 2026-07~09 시험",[r for r in rows if r[0].startswith("2026-06")],[r for r in rows if r[0]>="2026-07"])
