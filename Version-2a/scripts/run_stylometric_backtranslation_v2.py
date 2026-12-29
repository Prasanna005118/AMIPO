#!/usr/bin/env python3
"""Conservative LINKSOCIAL bio back-translation pilot v2."""
from __future__ import annotations
import argparse, gc, json, logging, random, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModel, AutoModelForSeq2SeqLM

ROOT = Path(__file__).resolve().parents[1]
INPUT = ROOT / 'data/cross_platform/linksocial/profiles.parquet'
OUT = ROOT / 'results/protectors/research/stylometric_backtranslation_v2'
CACHE = Path.home() / '.cache/huggingface/hub'
EN_DE = CACHE / 'models--Helsinki-NLP--opus-mt-en-de/snapshots/6183067f769a302e3861815543b9f312c71b0ca4'
DE_EN = CACHE / 'models--Helsinki-NLP--opus-mt-de-en/snapshots/1a922f3b32a8e809e17a47d4b32142d8105924e5'
SEMANTIC_MODEL = 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2'

EN = set('the and is are was were with for from of to in on at my your our you we i he she they it this that have has had love work working based professional consultant designer developer father mother coach writer founder photographer business marketing technology engineer artist creative a an as by who which its their his her me am do does not just about into over'.split())
NON_EN = set('je suis mon ma mes chez avec pour dans une des les est et le la du de que y en ella ellas ellos los las una con para soy trabajo der die das und ist mit ein eine ich'.split())
STOP = set('a an the and or but if then else of to in on at for from by with as is am are was were be been being have has had do does did this that these those it its i me my we our you your he she they them their who which what when where how not no just into over under'.split())
# Protect URL/email/contact tokens, handles, hashtags, dates/numbers, acronyms and
# likely proper names. This is deliberately conservative, not a full NER system.
PROTECT_PATTERNS = [
 re.compile(r'https?://[^\s<>()]+|www\.[^\s<>()]+', re.I),
 re.compile(r'\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b', re.I),
 re.compile(r'(?<!\w)@[A-Za-z0-9_.]{2,}'), re.compile(r'(?<!\w)#[A-Za-z0-9_]+'),
 re.compile(r'\b(?:\+?\d[\d().\- /]{5,}\d)\b'),
 re.compile(r'\b(?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?\b'),
 re.compile(r'\b[A-Z]{2,}(?:[-&][A-Z]{2,})*\b'),
 re.compile(r"\b[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*(?:\s+(?:[A-Z][a-z]+(?:[-'][A-Z]?[a-z]+)*|of|the|and|&)){1,5}\b"),
 re.compile(r"\b[A-Z][a-z]{2,}(?:[-'][A-Za-z]+)*\b")]

def english(s):
 t=re.findall(r'[a-zA-Z]+',s.lower()); return len(t)>=5 and sum(x in EN for x in t)>=2 and sum(x in EN for x in t)>sum(x in NON_EN for x in t)
def mask_entities(s):
 spans=[]
 for p in PROTECT_PATTERNS: spans.extend((m.start(),m.end()) for m in p.finditer(s))
 spans.sort(); merged=[]
 for a,b in spans:
  if merged and a<=merged[-1][1]: merged[-1]=(merged[-1][0],max(b,merged[-1][1]))
  else: merged.append((a,b))
 out=[]; mapping={}; pos=0
 for i,(a,b) in enumerate(merged):
  key=f'ZXQKEEP{i:04d}QXZ'; out.extend([s[pos:a],key]); mapping[key]=s[a:b]; pos=b
 out.append(s[pos:]); return ''.join(out),mapping
def restore(s,mapping):
 ok=all(s.count(k)==1 for k in mapping)
 for k,v in mapping.items(): s=s.replace(k,v)
 return s,ok
def overlap(a,b):
 def words(x): return {w for w in re.findall(r"[a-zA-Z0-9']+",x.lower()) if len(w)>2 and w not in STOP}
 x,y=words(a),words(b); return len(x&y)/max(1,len(x))
def repetition(s):
 w=re.findall(r'\b\w+\b',s.lower()); bg=list(zip(w,w[1:])); return 1-len(set(bg))/max(1,len(bg)) if len(w)>=5 else 0.0
def load_trans(path):
 if not path.exists(): raise FileNotFoundError(f'Cached translation model missing: {path}')
 return AutoTokenizer.from_pretrained(str(path),local_files_only=True),AutoModelForSeq2SeqLM.from_pretrained(str(path),local_files_only=True).eval()
def translate(texts,tok,model,batch,maxlen):
 out=[]
 for i in range(0,len(texts),batch):
  enc=tok(texts[i:i+batch],return_tensors='pt',padding=True,truncation=True,max_length=maxlen)
  with torch.inference_mode(): gen=model.generate(**enc,num_beams=2,do_sample=False,max_length=maxlen,early_stopping=True)
  out.extend(tok.batch_decode(gen,skip_special_tokens=True)); logging.info('Translated %d/%d',len(out),len(texts))
 return out
def embed(texts,tok,model,batch=16):
 chunks=[]
 for i in range(0,len(texts),batch):
  enc=tok(texts[i:i+batch],return_tensors='pt',padding=True,truncation=True,max_length=256)
  with torch.inference_mode():
   h=model(**enc).last_hidden_state; mask=enc['attention_mask'].unsqueeze(-1).to(h.dtype); v=(h*mask).sum(1)/mask.sum(1).clamp(min=1); chunks.append(F.normalize(v,p=2,dim=1).cpu().numpy())
 return np.vstack(chunks)
def main():
 ap=argparse.ArgumentParser(); ap.add_argument('--identities',type=int,default=100); ap.add_argument('--batch-size',type=int,default=8); ap.add_argument('--seed',type=int,default=42); ap.add_argument('--content-threshold',type=float,default=.50); ap.add_argument('--semantic-threshold',type=float,default=.88); ap.add_argument('--min-length-ratio',type=float,default=.60); ap.add_argument('--max-length-ratio',type=float,default=1.50); ap.add_argument('--semantic-model',default=SEMANTIC_MODEL); ap.add_argument('--semantic-local-only',action='store_true'); ap.add_argument('--max-length',type=int,default=256); a=ap.parse_args()
 logging.basicConfig(level=logging.INFO,format='%(asctime)s [%(levelname)s] %(message)s'); torch.set_num_threads(min(8,torch.get_num_threads()))
 if not INPUT.exists(): raise FileNotFoundError(INPUT)
 original=pd.read_parquet(INPUT); required={'identity_id','platform','bio','split'}
 if not required.issubset(original.columns): raise ValueError(f'Missing columns: {required-set(original.columns)}')
 df=original.copy(); df['bio']=df['bio'].fillna('').astype(str); train=df[(df.split=='train')&(df.bio.str.strip()!='')]; ids=train.identity_id.drop_duplicates().tolist(); rng=random.Random(a.seed); chosen=set(rng.sample(ids,min(a.identities,len(ids))))
 pilot=train[train.identity_id.isin(chosen)].copy().rename_axis('source_index').reset_index(); eligible=pilot.bio.map(english); candidates=pilot[eligible].copy(); logging.info('Rows=%d; train=%d; selected identities=%d; selected profiles=%d; English candidates=%d',len(df),len(train),len(chosen),len(pilot),len(candidates))
 masked=[]; maps=[]
 for s in candidates.bio.tolist(): m,mp=mask_entities(s); masked.append(m); maps.append(mp)
 tok,mod=load_trans(EN_DE); de=translate(masked,tok,mod,a.batch_size,a.max_length); del tok,mod; gc.collect()
 tok,mod=load_trans(DE_EN); back=translate(de,tok,mod,a.batch_size,a.max_length); del tok,mod; gc.collect()
 restored=[]; intact=[]
 for s,mp in zip(back,maps): x,ok=restore(s,mp); restored.append(x); intact.append(ok)
 logging.info('Loading semantic model %s',a.semantic_model); st=AutoTokenizer.from_pretrained(a.semantic_model,local_files_only=a.semantic_local_only); sm=AutoModel.from_pretrained(a.semantic_model,local_files_only=a.semantic_local_only).eval(); vec=embed(candidates.bio.tolist()+restored,st,sm); del st,sm; gc.collect(); n=len(candidates); sims=(vec[:n]*vec[n:]).sum(1)
 audit=[]; replacements={}
 for i,row in enumerate(candidates.itertuples(index=False)):
  before,after=row.bio,restored[i]; ov=overlap(before,after); lr=len(after.strip())/max(1,len(before.strip())); rr=repetition(after); checks={'changed':before.strip()!=after.strip(),'protected_spans_intact':bool(intact[i]),'content_overlap_ok':ov>=a.content_threshold,'semantic_similarity_ok':float(sims[i])>=a.semantic_threshold,'length_ratio_ok':a.min_length_ratio<=lr<=a.max_length_ratio,'repetition_ok':rr<=.20}; accepted=all(checks.values())
  if accepted: replacements[int(row.source_index)]=after
  audit.append({'source_index':int(row.source_index),'identity_id':row.identity_id,'platform':row.platform,'original_bio':before,'backtranslated_bio':after,'content_overlap':ov,'semantic_similarity':float(sims[i]),'length_ratio':lr,'repetition_ratio':rr,'protected_span_count':len(maps[i]),**checks,'accepted':accepted,'rejection_reasons':';'.join(k for k,v in checks.items() if not v)})
 protected=df.copy()
 for idx,value in replacements.items(): protected.at[idx,'bio']=value
 nonbio=[c for c in original.columns if c!='bio']; nonbio_ok=original[nonbio].equals(protected[nonbio]); hold=original.split.isin(['validation','test']); hold_ok=original.loc[hold,'bio'].fillna('').astype(str).equals(protected.loc[hold,'bio'].fillna('').astype(str)); empty=original.bio.fillna('').astype(str).str.strip().eq(''); empty_ok=original.loc[empty,'bio'].fillna('').astype(str).equals(protected.loc[empty,'bio'].fillna('').astype(str))
 if not(nonbio_ok and hold_ok and empty_ok): raise RuntimeError('Integrity check failed; no output written.')
 OUT.mkdir(parents=True,exist_ok=True); data=OUT/'linksocial_profiles_backtranslated_v2.parquet'; csv=OUT/'backtranslation_v2_audit.csv'; manifest=OUT/'run_manifest.json'; protected.to_parquet(data,index=False); adf=pd.DataFrame(audit); adf.to_csv(csv,index=False)
 meta={'method':'EN-DE-EN back-translation with heuristic protected spans and multilingual embedding gate','semantic_model':a.semantic_model,'semantic_threshold':a.semantic_threshold,'content_overlap_threshold':a.content_threshold,'length_ratio_bounds':[a.min_length_ratio,a.max_length_ratio],'seed':a.seed,'sampled_training_identities':len(chosen),'sampled_profiles':len(pilot),'english_candidates':len(candidates),'accepted_transformations':len(replacements),'mean_semantic_similarity':float(np.mean(sims)) if len(sims) else None,'integrity':{'non_bio_columns_unchanged':bool(nonbio_ok),'validation_test_unchanged':bool(hold_ok),'empty_bios_unchanged':bool(empty_ok)},'limitations':['Protected-span detection is heuristic, not complete NER.','Embedding cosine is a semantic proxy, not factual-equivalence proof.','Only sampled training identities are changed in this pilot; no test privacy claim.','No formal differential privacy guarantee.']}; manifest.write_text(json.dumps(meta,indent=2,ensure_ascii=False))
 print('\nBACK-TRANSLATION V2 COMPLETE'); print(f'Selected identities: {len(chosen)} | profiles: {len(pilot)} | English candidates: {len(candidates)}'); print(f'Accepted: {len(replacements)} | rejected: {len(candidates)-len(replacements)} | mean semantic cosine: {np.mean(sims):.4f}'); print(f'Integrity: non-bio={nonbio_ok}, holdout={hold_ok}, empty={empty_ok}'); print(f'Data: {data}\nAudit: {csv}\nManifest: {manifest}')
if __name__=='__main__': main()
