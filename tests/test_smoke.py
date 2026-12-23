import pytest
from greenagronet.data import BK,CLASSES,HEALTHY
def test_class_order():
    assert len(CLASSES)==12 and len(set(CLASSES))==12
    assert all(CLASSES[i].endswith('healthy') for i in HEALTHY)
def test_hash_search():
    t=BK();t.add(0,0);t.add(15,1);assert t.find(1,1)==[0]
def test_networks():
    torch=pytest.importorskip('torch')
    from greenagronet.models import GhostNet,ISegN,seg_loss
    x=torch.rand(1,3,224,224)
    with torch.no_grad():
        z,f=GhostNet(.5).eval()(x,True);assert z.shape==(1,12)
        mask=ISegN().eval()(x);assert mask.shape==(1,1,224,224)
        assert torch.isfinite(seg_loss(mask,torch.zeros_like(mask)))
