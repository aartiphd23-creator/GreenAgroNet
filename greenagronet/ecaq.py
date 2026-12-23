"""CPU ONNX Runtime INT8/FP32 precision search; energy estimates require supplied watts."""
import argparse,json,time
from pathlib import Path
import numpy as np, torch, onnx, onnxruntime as ort
from onnxruntime.quantization import quantize_static, CalibrationDataReader, QuantFormat, QuantType
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score
from .data import read_rows,HEALTHY,write_rows
from .train import LeafData,load_model

class Wrapper(torch.nn.Module):
    def __init__(self,m):super().__init__();self.m=m
    def forward(self,x):return self.m(x,True)
class Reader(CalibrationDataReader):
    def __init__(self,xs):self.xs=xs;self.rewind()
    def get_next(self):return next(self.it,None)
    def rewind(self):self.it=iter([{'image':x} for x in self.xs])
def session(p,threads):
    opt=ort.SessionOptions();opt.intra_op_num_threads=threads;opt.inter_op_num_threads=1
    return ort.InferenceSession(str(p),sess_options=opt,providers=['CPUExecutionProvider'])
def pareto(rows):
    return [r for r in rows if not any(
        q['macro_f1']>=r['macro_f1'] and q['energy_j']<=r['energy_j'] and q['latency_ms']<=r['latency_ms'] and
        (q['macro_f1']>r['macro_f1'] or q['energy_j']<r['energy_j'] or q['latency_ms']<r['latency_ms']) for q in rows)]
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--segmenter',required=True);p.add_argument('--out',required=True);p.add_argument('--estimated-watts',type=float,required=True,help='Documented device power assumption; not measured telemetry');p.add_argument('--power-source',required=True);p.add_argument('--energy-budget',type=float,default=.22);p.add_argument('--max-f1-drop',type=float,default=.002);p.add_argument('--threads',type=int,default=1);p.add_argument('--repeats',type=int,default=3);p.add_argument('--calibration-n',type=int,default=128);a=p.parse_args()
    if a.estimated_watts<=0 or a.repeats<1:raise ValueError('Invalid profiling parameters')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    m,ck=load_model(a.checkpoint,'cpu');seg,sc=load_model(a.segmenter,'cpu')
    if ck['kind']!='student' or sc['raw']!=ck['raw']:raise ValueError('Student and consistent segmenter required')
    rows=[r for r in read_rows(a.manifest) if r['split']=='val'];dl=DataLoader(LeafData(a.root,rows,raw=ck['raw']),batch_size=1)
    # Cache validation images and lesion probabilities. Never use test data.
    xs=[];ys=[];masks=[]
    with torch.no_grad():
        for x,y in dl:
            xs.append(x.numpy());ys.append(int(y));masks.append(seg(x).sigmoid().numpy() if int(y) not in HEALTHY else None)
    if not xs or set(ys)!=set(range(12)):raise ValueError('Full 12-class validation set required')
    base=out/'fp32.onnx';torch.onnx.export(Wrapper(m),torch.zeros(1,3,224,224),str(base),input_names=['image'],output_names=['logits','features'],opset_version=17,do_constant_folding=True,dynamo=False)
    graph=onnx.load(str(base));groups={}
    # Actual ONNX Conv nodes grouped by exported module scope; alternate selected blocks stay FP32.
    for node in graph.graph.node:
        if node.op_type!='Conv':continue
        parts=node.name.split('/')
        key='/'.join(parts[:4]) if len(parts)>4 else node.name
        groups.setdefault(key,[]).append(node.name)
    if not groups:raise RuntimeError('No quantizable Conv nodes')
    rng=np.random.default_rng(42);cal=[xs[i] for i in rng.choice(len(xs),min(a.calibration_n,len(xs)),replace=False)]
    b=session(base,a.threads);ref=[b.run(None,{'image':x}) for x in xs];yt=np.array(ys)
    ref_f1=f1_score(yt,[z[0].argmax() for z in ref],average='macro',labels=list(range(12)),zero_division=0)
    results=[];sensitivity=[]
    def assess(name,nodes):
        path=base if not nodes else out/f'{name}.onnx'
        if nodes:quantize_static(str(base),str(path),Reader(cal),quant_format=QuantFormat.QDQ,activation_type=QuantType.QUInt8,weight_type=QuantType.QInt8,nodes_to_quantize=nodes,op_types_to_quantize=['Conv'])
        rt=session(path,a.threads);pred=[];dist=[]
        for x,refout,mask in zip(xs,ref,masks):
            z,f=rt.run(None,{'image':x});pred.append(z.argmax())
            if mask is not None:
                w=torch.nn.functional.interpolate(torch.from_numpy(mask),size=f.shape[-2:],mode='bilinear',align_corners=False).numpy()
                if w.sum()>1e-8:dist.append(float((((f-refout[1])**2).mean(axis=1,keepdims=True)*w).sum()/w.sum()))
        f1=float(f1_score(yt,pred,average='macro',labels=list(range(12)),zero_division=0))
        durations=[]
        for _ in range(a.repeats):
            for j in range(50):rt.run(['logits'],{'image':xs[j%len(xs)]})
            t=time.perf_counter()
            for j in range(200):rt.run(['logits'],{'image':xs[j%len(xs)]})
            durations.append((time.perf_counter()-t)/200)
        sec=float(np.mean(durations))
        r=dict(name=name,onnx=str(path),quantized_conv_count=len(nodes),macro_f1=f1,f1_drop=float(ref_f1-f1),lesion_feature_distortion=float(np.mean(dist)) if dist else None,latency_ms=sec*1000,energy_j=sec*a.estimated_watts,energy_type='estimated_model_only',size_bytes=path.stat().st_size)
        results.append(r);return r
    assess('fp32',[])
    # Group-wise perturbation, using downstream lesion-weighted feature-map distortion.
    for i,(key,nodes) in enumerate(groups.items()):
        r=assess(f'group_{i}',nodes)
        if r['lesion_feature_distortion'] is None:raise ValueError('No usable diseased validation lesion probabilities')
        sensitivity.append((max(0,r['f1_drop'])+r['lesion_feature_distortion'],key,nodes))
    sensitivity.sort(key=lambda v:v[0]);all_nodes=[n for _,_,nodes in sensitivity for n in nodes]
    assess('uniform_conv_int8',all_nodes)
    for fraction in (.25,.5,.75):
        k=max(1,int(len(sensitivity)*fraction));assess(f'mixed_{int(fraction*100)}',[n for _,_,ns in sensitivity[:k] for n in ns])
    write_rows(out/'precision_candidates.csv',results)
    (out/'sensitivity.json').write_text(json.dumps([{'score':s,'group':k,'nodes':n} for s,k,n in sensitivity],indent=2))
    feasible=[r for r in results if r['f1_drop']<=a.max_f1_drop and r['energy_j']<=a.energy_budget]
    frontier=pareto(feasible);selected=min(frontier,key=lambda r:(r['energy_j'],r['latency_ms'],-r['macro_f1'])) if frontier else None
    (out/'selection.json').write_text(json.dumps({'selected':selected,'frontier':frontier,'power_source':a.power_source,'estimated_watts':a.estimated_watts,'backend':'ONNX Runtime CPU','threads':a.threads,'energy_budget':a.energy_budget,'max_f1_drop':a.max_f1_drop,'warning':'Energy is an estimate, not power telemetry. FP16 omitted; INT8 Conv only; no claim of full integer execution.'},indent=2))
    print('Selected:',selected)
if __name__=='__main__':main()
