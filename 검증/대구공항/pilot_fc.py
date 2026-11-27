exec(open('pilot.py',encoding='utf-8').read().split('rows=[]')[0])
fc=json.load(open('fc143.json'))['hourly']; F={}
for t,T,RH,ws,sw,cc in zip(fc['time'],fc['temperature_2m'],fc['relative_humidity_2m'],fc['wind_speed_10m'],fc['shortwave_radiation'],fc['cloud_cover']):
    F[t.replace('T',' ')]=dict(ta=T,hm=RH,ws=ws/3.6,sw=sw*0.0036,ca=cc/10)
tr=[];te=[]
bt={h:[] for h in range(24)}; bh={h:[] for h in range(24)}
for t,r in A.items():
    if t.startswith('2026-06') and t in F and not np.isnan(f(r['ta'])):
        bt[int(t[11:13])].append(f(r['ta'])-F[t]['ta']); bh[int(t[11:13])].append(f(r['hm'])-F[t]['hm'])
bt={k:np.mean(v) for k,v in bt.items()}; bh={k:np.mean(v) for k,v in bh.items()}
for t,r in sorted(A.items()):
    if t not in K or t not in F or not t.startswith('2026'): continue
    hr=int(t[11:13]); fk=feels(*K[t])
    if t<'2026-07':
        ta,hm=f(r['ta']),f(r['hm'])
        if np.isnan(ta) or np.isnan(hm): continue
        st=feels(ta,hm); tr.append((fk-st,[ta,hm,f(r['ws']),f(r['icsr']),f(r['dc10Tca']),hr]))
    else:
        x=F[t]; ta=x['ta']+bt[hr]; hm=min(100,max(5,x['hm']+bh[hr])); st=feels(ta,hm)
        te.append((fk,feels(x['ta'],x['hm']),st,[ta,hm,x['ws'],x['sw'],x['ca'],hr]))
Xtr=np.array([x for _,x in tr]); ytr=np.array([y for y,_ in tr])
m=HistGradientBoostingRegressor(max_iter=300,learning_rate=0.05,max_leaf_nodes=15,random_state=0).fit(Xtr,ytr)
fk=np.array([a[0] for a in te]); raw=np.array([a[1] for a in te]); st=np.array([a[2] for a in te]); X=np.array([a[3] for a in te])
ai=st+m.predict(X)
print('시험',len(te),'실제33↑',int((fk>=33).sum()),'35↑',int((fk>=35).sum()))
for nm,p in [('현행 예보 그대로',raw),('AI(6월 계측 학습+예보 입력)',ai)]:
    rm=np.sqrt(np.mean((p-fk)**2)); fn=int(((p<33)&(fk>=33)).sum()); fp=int(((p>=33)&(fk<33)).sum()); tp=int(((p>=33)&(fk>=33)).sum())
    fn5=int(((p<35)&(fk>=35)).sum())
    print(f"{nm}: RMSE {rm:.2f} 33놓침 {fn} 헛경보 {fp} F1 {2*tp/(2*tp+fp+fn):.2f} 35놓침 {fn5}")
for mg in (0,0.3,0.5,0.8,1.0):
    for nm,p in [('현행',raw),('AI',ai)]:
        fn=int(((p<35-mg)&(fk>=35)).sum()); fp=int(((p>=35-mg)&(fk<35)).sum()); fn3=int(((p<33-mg)&(fk>=33)).sum()); fp3=int(((p>=33-mg)&(fk<33)).sum())
        print(f"여유 {mg}: {nm} 35놓침 {fn} 헛경보 {fp} | 33놓침 {fn3} 헛경보 {fp3}")
