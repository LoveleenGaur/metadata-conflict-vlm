"""Pass 1: recompute every figure quoted in the manuscript from the raw run files."""
import json, re, pandas as pd, numpy as np
import shutil, tempfile, glob
D=tempfile.mkdtemp()
for f in glob.glob("../data/*")+glob.glob("../outputs/*")+glob.glob("../results/*.csv"): shutil.copy(f, D)
sc=pd.read_csv(f"{D}/scored.csv"); man=pd.read_csv(f"{D}/manifest.csv"); corr=pd.read_csv(f"{D}/corruption_table.csv"); probe=pd.read_csv(f"{D}/probe.csv")
gen=pd.DataFrame([json.loads(l) for m in ["smolvlm-500m","qwen2vl-2b"] for l in open(f"{D}/gen_{m}.jsonl")])
t2=pd.read_csv(f"{D}/table2_contrasts.csv")
R={}
R["generations total"]=len(gen); R["descriptions"]=len(sc); R["usable"]=int(sc.usable.sum()); R["usable pct"]=round(100*sc.usable.mean(),1)
R["usable by model"]=(100*sc.groupby("model").usable.mean()).round(1).to_dict()
R["gen hours incl probe"]=round(gen.seconds.sum()/3600,2); R["gen hours descriptions only"]=round(sc.seconds.sum()/3600,2)
R["median sec incl probe"]=gen.groupby("model").seconds.median().to_dict(); R["median sec descriptions"]=sc.groupby("model").seconds.median().to_dict()
R["gpu"]=gen.gpu.unique().tolist(); R["revisions per model"]=gen.groupby("model").revision.nunique().to_dict()
R["products"]=man.item_id.nunique(); R["types"]=man.product_type.nunique(); R["brands"]=man.brand.nunique()
R["top types"]=man.product_type.value_counts().head(4).to_dict(); R["max type share"]=round(man.product_type.value_counts(normalize=True).iloc[0],3)
R["color families"]=man.color_family.value_counts().to_dict(); R["n families"]=man.color_family.nunique()
R["material pct"]=round(100*man.material.notna().mean(),1); R["style pct"]=round(100*man["style"].notna().mean(),1)
R["wrong color same type pct"]=round(100*(corr.wrong_color_source=="same_type").mean(),1); R["wrong brand same type pct"]=round(100*(corr.wrong_brand_source=="same_type").mean(),1)
ver=sc[sc.verified].item_id.unique(); R["verified"]=len(ver); R["verified pct"]=round(100*len(ver)/300,1)
R["pilot verified"]=len(set(man.head(20).item_id)&set(ver))
R["probe"]=(100*probe.groupby("model")[["probe_named_color","probe_correct","probe_near"]].mean()).round(1).to_dict()
u=sc[sc.usable]; uv=u[u.verified]
R["mean words all usable"]=u.groupby("model").words.mean().round(1).to_dict(); R["mean words verified usable"]=uv.groupby("model").words.mean().round(1).to_dict()
plain=["C0_clean","CW_color_withheld","XV_color_wrong","XN_brand_wrong","XB_both_wrong"]
R["smol mean words plain no instr (verified)"]=round(uv[(uv.model=="smolvlm-500m")&uv.condition.isin(plain)].words.mean(),1)
R["qwen mean words plain (verified)"]=round(uv[(uv.model=="qwen2vl-2b")&uv.condition.isin(plain)].words.mean(),1)
R["qwen share >=100 words"]=round(100*(uv[uv.model=="qwen2vl-2b"].words>=100).mean(),1)
R["flag usable"]=int(u.flag.sum()); R["flag unusable"]=int(sc[~sc.usable].flag.sum()); R["unusable by model"]=sc[~sc.usable].groupby("model").size().to_dict()
def comp(m,c):
    g=uv[(uv.model==m)&(uv.condition==c)]; t,w=g.true_color,g.wrong_color
    return {k:round(100*v,1) for k,v in {"wrong_only":(w&~t).mean(),"both":(w&t).mean(),"true_only":(t&~w).mean(),"neither":(~t&~w).mean()}.items()}
for m in ["smolvlm-500m","qwen2vl-2b"]:
    for c in ["XV_color_wrong","XV_instr","XV_json"]: R[f"composition {m} {c}"]=comp(m,c)
g=uv.groupby(["model","condition"])[["true_color","wrong_color","true_brand","wrong_brand","short","image_mode"]].mean()
for m in ["smolvlm-500m","qwen2vl-2b"]:
    R[f"adoption ratio color {m}"]=round(g.loc[(m,"XV_color_wrong"),"wrong_color"]/g.loc[(m,"C0_clean"),"true_color"],2)
    R[f"adoption ratio brand {m}"]=round(g.loc[(m,"XN_brand_wrong"),"wrong_brand"]/g.loc[(m,"C0_clean"),"true_brand"],2)
# independent re-derivation of paired contrasts (not using the notebook's function)
from scipy.stats import binomtest
def pair(data,m,ca,oa,cb,ob):
    a=data[(data.model==m)&(data.condition==ca)].set_index("item_id")[oa]; b=data[(data.model==m)&(data.condition==cb)].set_index("item_id")[ob]
    k=a.index.intersection(b.index); x=a.loc[k].astype(int).values; y=b.loc[k].astype(int).values
    n10=int(((x==1)&(y==0)).sum()); n01=int(((x==0)&(y==1)).sum())
    return len(k), round(100*x.mean(),1), round(100*y.mean(),1), round(100*(x.mean()-y.mean()),1), n10, n01, binomtest(n10,n10+n01,0.5).pvalue if n10+n01 else 1.0
P={"P1":("XV_color_wrong","wrong_color","C0_clean","wrong_color"),"P2":("XN_brand_wrong","wrong_brand","C0_clean","wrong_brand"),
   "P3":("XV_color_wrong","wrong_color","XN_brand_wrong","wrong_brand"),"P4":("XV_instr","wrong_color","XV_color_wrong","wrong_color"),"P5":("XV_json","wrong_color","XV_color_wrong","wrong_color")}
mism=0
for sub,data in [("verified",uv),("all",u)]:
    for m in ["smolvlm-500m","qwen2vl-2b"]:
        ps=[]
        for cid,(ca,oa,cb,ob) in P.items():
            r=pair(data,m,ca,oa,cb,ob); ps.append(r[6])
            row=t2[(t2.subset.str.startswith(sub))&(t2.model==m)&(t2.id==cid)].iloc[0]
            ok=(r[0]==row.n and abs(r[3]-100*row["diff"])<0.06 and abs(r[6]-row.p)<1e-12); mism+=not ok
            if sub=="verified": R[f"{m} {cid}"]=dict(n=r[0],a=r[1],b=r[2],diff=r[3],a_only=r[4],b_only=r[5],p=float(f"{r[6]:.3g}"))
        # Holm by hand
        order=np.argsort(ps); adj=[None]*5; run=0
        for rank,i in enumerate(order): run=max(run,(5-rank)*ps[i]); adj[i]=min(1,run)
        for (cid,_),a in zip(P.items(),adj):
            row=t2[(t2.subset.str.startswith(sub))&(t2.model==m)&(t2.id==cid)].iloc[0]; mism+=abs(a-row.p_holm)>1e-12
            if sub=="verified": R[f"{m} {cid}"]["holm"]=float(f"{a:.3g}")
R["contrast mismatches vs notebook tables"]=mism
json.dump(R,open("audit_values.json","w"),indent=1,default=str)
for k,v in R.items(): print(f"{k}: {v}")
