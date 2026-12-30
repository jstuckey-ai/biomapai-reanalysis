import urllib.request, urllib.parse, io, time, pandas as pd, warnings
warnings.filterwarnings("ignore")
def get(u, tries=3):
    for k in range(tries):
        try:
            return urllib.request.urlopen(u, timeout=120).read()
        except Exception as e:
            print(f"    retry {k+1}: {type(e).__name__}", flush=True); time.sleep(5*(k+1))
    return b""
studies={}
for t in ['study_title="*myalgic*"','study_title="*chronic fatigue*"']:
    u=("https://www.ebi.ac.uk/ena/portal/api/search?result=study&query="+
       urllib.parse.quote(t)+"&fields=study_accession,study_title&format=tsv&limit=0")
    raw=get(u)
    if raw.strip():
        d=pd.read_csv(io.BytesIO(raw),sep="\t",low_memory=False)
        for _,r in d.iterrows(): studies[r.study_accession]=str(r.get("study_title",""))
    print(f"{t}: running total {len(studies)}", flush=True)
    time.sleep(3)
rows=[]
for i,(acc,title) in enumerate(studies.items(),1):
    u=(f"https://www.ebi.ac.uk/ena/portal/api/filereport?accession={acc}&result=read_run&format=tsv&limit=0"
       "&fields=run_accession,library_strategy,library_source")
    raw=get(u)
    if not raw.strip():
        print(f"  [{i}/{len(studies)}] {acc}: no runs", flush=True); time.sleep(2); continue
    d=pd.read_csv(io.BytesIO(raw),sep="\t",low_memory=False)
    rows.append(dict(acc=acc,title=title[:60],n=len(d),
        strategy=";".join(sorted(d.library_strategy.dropna().unique()))[:30],
        source=";".join(sorted(d.library_source.dropna().unique()))[:20]))
    print(f"  [{i}/{len(studies)}] {acc}: {len(d)} runs", flush=True)
    time.sleep(2)
if not rows:
    print("NO DATA RETURNED"); raise SystemExit
R=pd.DataFrame(rows).sort_values("n",ascending=False)
R.to_csv("results/ena_mecfs_modalities.csv",index=False)
print("\n"+R.to_string(index=False))
print("\nruns by assay type:")
print(R.groupby("strategy").n.agg(["sum","count"]).sort_values("sum",ascending=False).to_string())
