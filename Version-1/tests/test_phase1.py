import tempfile,unittest
import pandas as pd
from src.data.synthetic import generate_synthetic_dataset,save_synthetic_dataset
from src.data.loader import load_dataset,normalize_dataframe
from src.data.validator import validate_dataframe,SchemaValidationError
class TestPhase1(unittest.TestCase):
 def test_synthetic(self):
  df=generate_synthetic_dataset(4,3,42); self.assertEqual(len(df),12); self.assertEqual(df.user_id.nunique(),4)
 def test_dataframe(self):
  df=load_dataset(generate_synthetic_dataset(3,2,42)); self.assertEqual(len(df),6); self.assertTrue(pd.api.types.is_datetime64tz_dtype(df.timestamp))
 def test_formats(self):
  with tempfile.TemporaryDirectory() as d:
   for p in save_synthetic_dataset(d,3,2,42).values(): self.assertEqual(len(load_dataset(p)),6)
 def test_validation(self):
  with self.assertRaises(SchemaValidationError): validate_dataframe(pd.DataFrame({"user_id":["u1"],"text":["x"]}))
 def test_structured(self):
  df=normalize_dataframe(generate_synthetic_dataset(2,1,42))
  for c in ("metadata","interaction","behavior"): self.assertTrue(all(isinstance(x,dict) for x in df[c]))
if __name__=="__main__": unittest.main(verbosity=2)
