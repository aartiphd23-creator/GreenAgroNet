import argparse,json
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score,precision_score,recall_score,f1_score,matthews_corrcoef,confusion_matrix,roc_auc_score,classification_report,roc_curve
from .data import read_rows,write_rows,CLASSES
from .train import LeafData,load_model

def metrics(y,p):
    pred=p.argmax(1);labels=sorted(set(y))
    auc=[]
    for c in labels:
        if len(set(y==c))==2:auc.append(roc_auc_score(y==c,p[:,c]))
    return dict(n=len(y),accuracy=float(accuracy_score(y,pred)),macro_precision=float(precision_score(y,pred,labels=labels,average='macro',zero_division=0)),macro_recall=float(recall_score(y,pred,labels=labels,average='macro',zero_division=0)),macro_f1=float(f1_score(y,pred,labels=labels,average='macro',zero_division=0)),mcc=float(matthews_corrcoef(y,pred)),macro_auc=float(np.mean(auc)) if auc else None)
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--manifest',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);p.add_argument('--split',choices=['test','external','val'],default='test');p.add_argument('--onnx');p.add_argument('--masks');p.add_argument('--device',default='cpu');a=p.parse_args()
    rows=[r for r in read_rows(a.manifest) if r['split']==a.split]
    if not rows:raise ValueError('Empty evaluation split')
    model,ck=load_model(a.checkpoint,a.device)
    if a.split=='external' and not all(r.get('mapping_verified','').lower()=='yes' for r in rows):raise ValueError('External manifest requires pathology-verified labels')
    if ck['kind']=='seg' and not a.masks:raise ValueError('Reference masks required')
    dl=DataLoader(LeafData(a.root,rows,raw=ck['raw'],mask_root=a.masks),batch_size=1)
    ort=None
    if a.onnx:
        import onnxruntime as o
        ort=o.InferenceSession(a.onnx,providers=['CPUExecutionProvider'])
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True);probs=[];truth=[];seg=[]
    with torch.no_grad():
        for x,y in dl:
            z=torch.from_numpy(ort.run(['logits'],{'image':x.numpy()})[0]) if ort else model(x.to(a.device)).cpu()
            if ck['kind']=='seg':
                b=(z.sigmoid()>=.5);t=y.bool();i=(b&t).sum().item();u=(b|t).sum().item();den=b.sum().item()+t.sum().item()
                seg.append(dict(dice=2*i/den if den else 1.,jaccard=i/u if u else 1.,pixel_accuracy=(b==t).float().mean().item()))
            else:probs.append(z.softmax(1).numpy()[0]);truth.append(int(y[0]))
    if seg:
        write_rows(out/'per_image_segmentation.csv',[{'path':r['path'],**m} for r,m in zip(rows,seg)])
        m={k:float(np.mean([r[k] for r in seg])) for k in seg[0]}
    else:
        import matplotlib;matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        y=np.array(truth);p=np.array(probs);m=metrics(y,p)
        write_rows(out/'predictions.csv',[dict(path=r['path'],group_id=r.get('group_id',r['path']),label=int(y[i]),pred=int(p[i].argmax()),**{f'p{j}':float(p[i,j]) for j in range(12)}) for i,r in enumerate(rows)])
        cm=confusion_matrix(y,p.argmax(1),labels=list(range(12)));np.savetxt(out/'confusion.csv',cm,fmt='%d',delimiter=',')
        (out/'class_report.json').write_text(json.dumps(classification_report(y,p.argmax(1),labels=list(range(12)),target_names=CLASSES,zero_division=0,output_dict=True),indent=2))
        fig,ax=plt.subplots(figsize=(9,8));ax.imshow(cm,cmap='Blues');ax.set(xticks=range(12),yticks=range(12),xticklabels=CLASSES,yticklabels=CLASSES,xlabel='Prediction',ylabel='Reference');plt.xticks(rotation=90);fig.tight_layout();fig.savefig(out/'confusion.png',dpi=200);plt.close(fig)
        fig,ax=plt.subplots()
        for j in sorted(set(y)):
            if len(set(y==j))>1:
                f,t,_=roc_curve(y==j,p[:,j]);ax.plot(f,t,label=CLASSES[j])
        ax.plot([0,1],[0,1],'k--');ax.set(xlabel='False positive rate',ylabel='True positive rate');ax.legend(fontsize=5);fig.tight_layout();fig.savefig(out/'roc.png',dpi=200);plt.close(fig)
    (out/'metrics.json').write_text(json.dumps(m,indent=2));print(m)
if __name__=='__main__':main()
