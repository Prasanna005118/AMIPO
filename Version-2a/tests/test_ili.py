import pytest
from evaluation.ili import normalized_leakage, calculate_ili, alpha_sweep

def test_normalized_leakage():
    assert normalized_leakage(.8,.5)==pytest.approx(.6)
    assert normalized_leakage(.4,.5)==0

def test_ili_endpoints():
    scores={"stylometric":.5,"metadata":.6,"temporal":.7,"behavioural":.4,"cross_platform":.8,"multimodal":.65}
    zero=calculate_ili(scores,alpha=0)
    one=calculate_ili(scores,alpha=1)
    assert zero["ili"]==pytest.approx(60.0)
    assert one["ili"]==pytest.approx(80.0)

def test_alpha_sweep_monotonic_when_max_exceeds_mean():
    scores={"stylometric":.2,"metadata":.3,"temporal":.9,"behavioural":.4,"cross_platform":.5,"multimodal":.6}
    vals=[x["ili"] for x in alpha_sweep(scores)]
    assert vals==sorted(vals)

def test_invalid_alpha():
    with pytest.raises(ValueError): calculate_ili({"x":.5},alpha=1.1)
