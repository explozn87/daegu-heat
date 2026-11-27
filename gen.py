# 대구 현장더위 예보 데이터 만들기: 현장별 내일(또는 지난여름 날짜) 시간별 체감온도와 휴식 판정
import json,math,urllib.request,datetime as dt,sys,os
H=os.path.dirname(os.path.abspath(__file__))
M=json.load(open(os.path.join(H,"model.json"))); B=json.load(open(os.path.join(H,"bias.json")))
SI=json.load(open(os.path.join(H,"sites.json"),encoding="utf-8")); FD=json.load(open(os.path.join(H,"feat_daegu.json")))
ASOS=os.environ.get("ASOS_JSON","")  # 지난여름 관측 실측(대구 ASOS 143) 파일, 없으면 다시보기는 이전 판 유지
def feels(T,RH):
    Tw=T*math.atan(0.151977*(RH+8.313659)**0.5)+math.atan(T+RH)-math.atan(RH-1.67633)+0.00391838*RH**1.5*math.atan(0.023101*RH)-4.686035
    return -0.2442+0.55399*Tw+0.45535*T-0.0022*Tw*Tw+0.00278*Tw*T+3.0
def pred(x):
    s=M["base"]
    for t in M["trees"]:
        i=0
        while not t[i][4]:
            f,th,l,r,_,_,ml=t[i]; v=x[f]
            i=(l if ml else r) if v is None else (l if v<=th else r)
        s+=t[i][5]
    return s
def fetch(date,hist,end=None):
    base="https://historical-forecast-api.open-meteo.com/v1/forecast" if hist else "https://api.open-meteo.com/v1/forecast"
    u=f"{base}?latitude=35.878&longitude=128.653&start_date={date}&end_date={end or date}&hourly=temperature_2m,relative_humidity_2m,wind_speed_10m,shortwave_radiation,cloud_cover&timezone=Asia%2FSeoul"
    import time
    for k in range(6):
        try: return json.loads(urllib.request.urlopen(u,timeout=90).read())["hourly"]
        except Exception as e:
            if k==5: raise
            time.sleep(20*(k+1))
obs={}
try:
    for r in json.load(open(ASOS,encoding="utf-8")):
        try: obs[r["tm"]]=feels(float(r["ta"]),float(r["hm"]))
        except: pass
except Exception: pass
def day(date,hist,label):
    fc=fetch(date,hist); out={"date":date,"label":label,"kind":"replay" if hist else "live","station_fc":[],"station_obs":[],"sites":{}}
    rows=[]
    for i,t in enumerate(fc["time"]):
        h=int(t[11:13]); T=fc["temperature_2m"][i]; RH=fc["relative_humidity_2m"][i]
        ta=T+B["bt"][h]; hm=min(100,max(5,RH+B["bh"][h]))
        rows.append((h,ta,hm,fc["wind_speed_10m"][i]/3.6,fc["shortwave_radiation"][i]*0.0036,fc["cloud_cover"][i]/10))
        out["station_fc"].append(round(feels(T,RH),1))
        o=obs.get(t.replace("T"," ")); out["station_obs"].append(round(o,1) if o is not None else None)
    for s in SI:
        d=FD[s["id"]]; c=M["cats"].index(s["cat"])
        out["sites"][s["id"]]=[round(feels(ta,hm)+pred([ta,hm,ws,sw,ca,h,c]+[d[k] for k in ["lst3","lst11","lst31","ndvi3","ndvi11","ndvi31"]]),1) for h,ta,hm,ws,sw,ca in rows]
    return out
def lvl(v,h):
    x=v+0.5
    if x>=38: return 4
    if x>=35: return 3 if 14<=h<17 else 2
    if x>=33: return 2
    if x>=31: return 1
    return 0
def week(date,hist):
    d0=dt.date.fromisoformat(date); end=(d0+dt.timedelta(days=6)).isoformat()
    fc=fetch(date,hist,end); res={s["id"]:[] for s in SI}
    for di in range(7):
        rows=[]
        for i in range(di*24,di*24+24):
            if i>=len(fc["time"]) or fc["temperature_2m"][i] is None: break
            t=fc["time"][i]; h=int(t[11:13]); T=fc["temperature_2m"][i]; RH=fc["relative_humidity_2m"][i]
            ta=T+B["bt"][h]; hm=min(100,max(5,RH+B["bh"][h]))
            rows.append((h,ta,hm,fc["wind_speed_10m"][i]/3.6,fc["shortwave_radiation"][i]*0.0036,fc["cloud_cover"][i]/10))
        if len(rows)<24: break
        for s in SI:
            d=FD[s["id"]]; c=M["cats"].index(s["cat"])
            v=[feels(ta,hm)+pred([ta,hm,ws,sw,ca,h,c]+[d[k] for k in ["lst3","lst11","lst31","ndvi3","ndvi11","ndvi31"]]) for h,ta,hm,ws,sw,ca in rows]
            L=[lvl(v[h],h) for h in range(6,20)]
            res[s["id"]].append({"date":(d0+dt.timedelta(days=di)).isoformat(),"max":round(max(v),1),"rest":sum(1 for x in L if x>=2),"stop":sum(1 for x in L if x>=3)})
    return res
today=(dt.datetime.utcnow()+dt.timedelta(hours=9)).date(); tm=(today+dt.timedelta(days=1)).isoformat()
days=[day(tm,False,"내일")]; days[0]["week"]=week(tm,False)
PREV=os.path.join(H,"data.json")
if not os.path.exists(ASOS) and os.path.exists(PREV):  # 자동 갱신(깃허브)에서는 지난여름 다시보기는 그대로 둔다
    days+= [d for d in json.load(open(PREV,encoding="utf-8"))["days"] if d["kind"]=="replay"]
else:
  for d,l in [("2026-08-03","지난여름 가장 더웠던 날"),("2026-07-27","지난여름 폭염일"),("2026-08-26","늦여름 폭염일")]:
    x=day(d,True,l); x["week"]=week(d,True); days.append(x)
json.dump({"made":(dt.datetime.utcnow()+dt.timedelta(hours=9)).isoformat(timespec="minutes"),"sites":SI,"days":days},open(os.path.join(H,"data.json"),"w",encoding="utf-8"),ensure_ascii=False)
for D in days: print(D["date"],D["label"],"관측소예보최고",max(D["station_fc"]),{k:max(v) for k,v in D["sites"].items()})
