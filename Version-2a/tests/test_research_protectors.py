import unittest, numpy as np, pandas as pd
from protectors.research.text_anonymizer import StylometricTextAnonymizer
from protectors.research.metadata_ldp import MetadataLDPProtector,MetadataLDPConfig
from protectors.research.temporal_correlated import CorrelationAwareTemporalProtector,TemporalCorrelatedConfig
from protectors.research.behavioral_sequence import BehavioralSequenceProtector

class TestProtectors(unittest.TestCase):
 def test_text(self):
  result,status,reason=StylometricTextAnonymizer().transform_one("soooo!!!  wow")
  self.assertEqual(result,"soooo!!!  wow")
  self.assertEqual(status,"skipped")
  self.assertEqual(reason,"too_short")
 def test_ldp(self):
  df=pd.DataFrame({"pair_id":["a","b"],"label":[1,0],"x":[1.,2.]})
  p=MetadataLDPProtector(MetadataLDPConfig(numeric_columns=("x",),numeric_bounds={"x":(0,3)},seed=1))
  o=p.transform(df); self.assertEqual(o.label.tolist(),df.label.tolist()); self.assertTrue(o.x.between(0,3).all())
 def test_temporal(self):
  y=CorrelationAwareTemporalProtector(TemporalCorrelatedConfig(noise_scale=1)).transform([1.,2.,3.])
  self.assertTrue(np.all(np.diff(y)>=0))
 def test_behavior(self):
  x=np.arange(60,dtype=float).reshape(20,3); y=BehavioralSequenceProtector().transform(x)
  self.assertEqual(x.shape,y.shape); self.assertTrue(np.isfinite(y).all())
if __name__=="__main__": unittest.main()
