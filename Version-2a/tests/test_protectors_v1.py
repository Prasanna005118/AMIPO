import pandas as pd
from protectors.v1 import OfflineTextProtector,MetadataProtector,TemporalProtector,BehavioralProtector,CrossPlatformProtector

def test_text_fallback_is_deterministic():
 p=OfflineTextProtector(); assert p.transform('hello   world !')=='hello world!'
def test_metadata_mask_and_drop():
 x=pd.DataFrame({'name':['a','b'],'age':[20,40]})
 y=MetadataProtector().transform(x,{'name':{'op':'mask','value':'X'},'age':{'op':'remove'}})
 assert list(y.columns)==['name'] and y.name.tolist()==['X','X']
def test_temporal_rounding():
 x=pd.DataFrame({'t':['2024-01-01T10:22:00Z']})
 y=TemporalProtector().transform(x,['t'],frequency='1h')
 assert y.t.iloc[0].minute==0
def test_behavioral_coarsen():
 x=pd.DataFrame({'a':range(100)})
 y=BehavioralProtector().transform(x,['a'],mode='coarsen',bins=5)
 assert y.a.nunique()<=5
def test_cross_platform_quantize():
 x=pd.DataFrame({'a':range(100)})
 y=CrossPlatformProtector().transform(x,['a'],mode='quantize',bins=8)
 assert y.a.nunique()<=8
