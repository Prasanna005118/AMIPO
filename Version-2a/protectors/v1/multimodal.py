from __future__ import annotations
import pandas as pd

class MultimodalProtector:
    """Composes per-modality protectors; mappings are modality -> (protector, kwargs)."""
    name='v1_multimodal'
    def transform(self,frame:pd.DataFrame,plans:dict):
        out=frame.copy()
        for modality,plan in plans.items():
            protector=plan['protector']; columns=plan['columns']; kwargs=plan.get('kwargs',{})
            protected=protector.transform(out,columns,**kwargs)
            # Preserve all columns outside this modality's declared field set.
            for c in columns:
                if c in protected: out[c]=protected[c]
                elif c in out: out=out.drop(columns=[c])
        return out
