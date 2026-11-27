import pystac_client,planetary_computer,rasterio,numpy as np,json,os,openpyxl
from rasterio.warp import transform
from rasterio.windows import from_bounds
from scipy.ndimage import uniform_filter
S=os.path.dirname(os.path.abspath(__file__))
lf=json.load(open(os.path.join(S,"lst_feat.json")))
names=list(lf); lats=[lf[n][0] for n in names]; lons=[lf[n][1] for n in names]
cat=pystac_client.Client.open("https://planetarycomputer.microsoft.com/api/stac/v1",modifier=planetary_computer.sign_inplace)
items=[]
for y in (2024,2025,2026):
    items+=list(cat.search(collections=["landsat-c2-l2"],intersects={"type":"Point","coordinates":[126.98,37.56]},datetime=f"{y}-06-01/{y}-09-15",query={"eo:cloud_cover":{"lt":20},"platform":{"in":["landsat-8","landsat-9"]}}).items())
keys=["lst3","lst11","lst31","ndvi3","ndvi11","ndvi31"]
acc={n:{k:[] for k in keys} for n in names}
def nanfilt(a,s):
    m=~np.isnan(a); v=np.where(m,a,0)
    num=uniform_filter(v,s,mode="nearest"); den=uniform_filter(m.astype("float32"),s,mode="nearest")
    return np.where(den>0.3,num/np.maximum(den,1e-6),np.nan)
for it in items:
    try:
        with rasterio.open(it.assets["lwir11"].href) as ds:
            xs,ys=transform("EPSG:4326",ds.crs,lons,lats)
            w=from_bounds(min(xs)-1500,min(ys)-1500,max(xs)+1500,max(ys)+1500,ds.transform).round_offsets().round_lengths()
            st=ds.read(1,window=w).astype("float32"); wt=ds.window_transform(w)
        with rasterio.open(it.assets["qa_pixel"].href) as qa: q=qa.read(1,window=w)
        with rasterio.open(it.assets["red"].href) as r4: red=r4.read(1,window=w).astype("float32")*2.75e-5-0.2
        with rasterio.open(it.assets["nir08"].href) as r5: nir=r5.read(1,window=w).astype("float32")*2.75e-5-0.2
        cl=(((q>>3)&1)|((q>>4)&1)|((q>>1)&1)).astype(bool)
        lst=np.where((st>0)&~cl,st*0.00341802+149.0-273.15,np.nan); lst=lst-np.nanmedian(lst)
        nd=np.where(~cl,(nir-red)/np.maximum(nir+red,1e-3),np.nan)
        F={"lst3":nanfilt(lst,3),"lst11":nanfilt(lst,11),"lst31":nanfilt(lst,31),"ndvi3":nanfilt(nd,3),"ndvi11":nanfilt(nd,11),"ndvi31":nanfilt(nd,31)}
        ok=0
        for n,x,y in zip(names,xs,ys):
            c,r=~wt*(x,y); r=int(r); c=int(c)
            if 0<=r<st.shape[0] and 0<=c<st.shape[1]:
                for k in keys:
                    v=F[k][r,c]
                    if not np.isnan(v): acc[n][k].append(float(v)); ok+=1
        print(it.datetime.date(),ok,flush=True)
    except Exception as e: print("skip",str(e)[:80])
out={n:{k:(float(np.mean(v)) if v else None) for k,v in d.items()} for n,d in acc.items()}
json.dump(out,open(os.path.join(S,"feat2.json"),"w")); print("done")
