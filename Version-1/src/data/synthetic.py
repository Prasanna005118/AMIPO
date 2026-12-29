from __future__ import annotations
import json
from datetime import timedelta
from pathlib import Path
import numpy as np
import pandas as pd
STYLES={"formal":(["In my view","From my perspective","I think"],["overall.","in practice."]),"casual":(["Honestly","Okay","Yeah"],["lol","anyway!"]),"technical":(["Observation:","Experiment:","Implementation note:"],["measured empirically.","after validation."]),"minimal":(["Quick note:","Update:","Today:"],["done.","next."])}
def generate_synthetic_dataset(users:int=12,posts_per_user:int=20,seed:int=42,start_timestamp:str="2026-01-01T00:00:00",platforms:tuple[str,...]=("platform_a","platform_b"))->pd.DataFrame:
    """Generate controlled artificial social records. TEST DATA ONLY."""
    if users<2 or posts_per_user<1: raise ValueError("users must be >=2 and posts_per_user >=1")
    rng=np.random.default_rng(seed); base=pd.Timestamp(start_timestamp,tz="UTC"); rows=[]; topics=["data","travel","music","books","coding"]; styles=list(STYLES)
    for u in range(users):
        uid=f"synthetic_user_{u+1:03d}"; style=styles[u%len(styles)]; hour=int(rng.choice([7,8,9,12,18,19,20,21,22])); session=int(rng.integers(1,5)); likes=int(rng.integers(1,30)); replies=int(rng.integers(0,10)); openers,closers=STYLES[style]
        for p in range(posts_per_user):
            ts=base+timedelta(days=p+int(rng.integers(0,3))); ts=ts.replace(hour=(hour+int(rng.normal(0,1.4)))%24,minute=int(rng.integers(0,60)),second=int(rng.integers(0,60)))
            topic=topics[p%len(topics)]
            signature_terms=["notably","frankly","consistently","briefly","clearly","actually","personally","typically","especially","simply","practically","generally"]
            signature=signature_terms[u % len(signature_terms)]
            if style=="technical": text=f"{openers[p%len(openers)]} the {topic} pipeline improved after test {p+1}; {signature}, {closers[p%len(closers)]}"
            elif style=="minimal": text=f"{openers[p%len(openers)]} {topic} update {p+1} {signature} {closers[p%len(closers)]}"
            elif style=="casual": text=f"{openers[p%len(openers)]}, the {topic} idea worked today! {signature} {closers[p%len(closers)]}"
            else: text=f"{openers[p%len(openers)]}, the {topic} discussion was useful. {signature}, {closers[p%len(closers)]}"
            rows.append({"user_id":uid,"text":text,"timestamp":ts.isoformat(),"platform":platforms[(u+p)%len(platforms)],"metadata":json.dumps({"device_family":["mobile","desktop","tablet"][u%3],"language":"en","location_region":f"region_{u%4}","account_age_bucket":["new","established","old"][u%3]}),"interaction":json.dumps({"likes":max(0,int(rng.normal(likes,max(1,likes*.25)))),"replies":max(0,int(rng.normal(replies,max(1,replies*.35)))),"shares":int(rng.integers(0,8))}),"behavior":json.dumps({"session_posts":max(1,int(rng.normal(session,1))),"following_count_bucket":["low","medium","high"][u%3],"active_hour_bucket":f"{hour:02d}","weekday_bias":["weekday","weekend","mixed"][u%3]})})
    return pd.DataFrame(rows)
def save_synthetic_dataset(output_dir:str|Path,users:int=12,posts_per_user:int=20,seed:int=42,start_timestamp:str="2026-01-01T00:00:00",platforms:tuple[str,...]=("platform_a","platform_b"))->dict[str,Path]:
    out=Path(output_dir); out.mkdir(parents=True,exist_ok=True); df=generate_synthetic_dataset(users,posts_per_user,seed,start_timestamp,platforms); records=df.to_dict(orient="records"); paths={"csv":out/"amipo_synthetic.csv","json":out/"amipo_synthetic.json","jsonl":out/"amipo_synthetic.jsonl"}; df.to_csv(paths["csv"],index=False); paths["json"].write_text(json.dumps(records,indent=2),encoding="utf-8");
    with paths["jsonl"].open("w",encoding="utf-8") as f:
        for r in records: f.write(json.dumps(r)+"\n")
    return paths
