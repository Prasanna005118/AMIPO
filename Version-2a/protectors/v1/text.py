from __future__ import annotations
import re
from dataclasses import dataclass
from typing import Callable, Iterable

@dataclass
class TextUtility:
    token_overlap: float
    length_ratio: float
    changed: bool

def measure_text_utility(original: str, protected: str) -> TextUtility:
    a=set(re.findall(r"\w+", str(original).lower())); b=set(re.findall(r"\w+", str(protected).lower()))
    overlap=len(a & b)/max(1,len(a | b))
    ratio=len(str(protected))/max(1,len(str(original)))
    return TextUtility(float(overlap),float(ratio),str(original)!=str(protected))

class OfflineTextProtector:
    """Deterministic test fallback. NOT a reproduction of PbT translation."""
    name="v1_offline_text_fallback"
    def __init__(self, synonym_map=None):
        self.synonym_map={str(k).lower():str(v) for k,v in (synonym_map or {}).items()}
    def transform(self, text: str) -> str:
        s=re.sub(r"\s+"," ",str(text)).strip()
        s=re.sub(r"\s+([,.!?;:])",r"\1",s)
        s=re.sub(r"\bcan't\b","cannot",s,flags=re.I)
        s=re.sub(r"\bwon't\b","will not",s,flags=re.I)
        if self.synonym_map:
            pattern=re.compile(r"\b("+"|".join(map(re.escape,self.synonym_map))+r")\b",re.I)
            s=pattern.sub(lambda m:self.synonym_map[m.group(0).lower()],s)
        return s
    def transform_many(self, texts: Iterable[str]) -> list[str]: return [self.transform(x) for x in texts]

class TranslationPbTProtector:
    """Optional HF translation round-trip backend; model IDs are user-configured."""
    name="v1_translation_pbt"
    def __init__(self, source_to_pivot: str, pivot_to_source: str, max_length: int=256, device: int=-1):
        try:
            from transformers import pipeline
        except ImportError as e: raise RuntimeError("Install transformers and a compatible torch build for translation PbT") from e
        self.a=pipeline("translation",model=source_to_pivot,device=device)
        self.b=pipeline("translation",model=pivot_to_source,device=device)
        self.max_length=int(max_length)
    def transform(self,text: str)->str:
        pivot=self.a(str(text),max_length=self.max_length)[0]["translation_text"]
        return self.b(pivot,max_length=self.max_length)[0]["translation_text"]
    def transform_many(self,texts): return [self.transform(x) for x in texts]
