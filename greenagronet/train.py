import argparse, json, random, hashlib
from pathlib import Path
import cv2, numpy as np, torch
from PIL import Image
from torch import nn
from torch.utils.data import Dataset, DataLoader
from torchvision.transforms import functional as TF
from sklearn.metrics import f1_score
from .data import read_rows, HEALTHY
from .models import GhostNet, ISegN, seg_loss, kd_loss

def enhance(x):
    med=cv2.medianBlur(x,3)
    lab=cv2.cvtColor(x,cv2.COLOR_RGB2LAB);lab[:,:,0]=cv2.createCLAHE(clipLimit=2.0,tileGridSize=(8,8)).apply(lab[:,:,0])
    cla=cv2.cvtColor(lab,cv2.COLOR_LAB2RGB)
    def psnr(y):
        mse=np.mean((x.astype(float)-y.astype(float))**2)
        return 10*np.log10(255**2/mse) if mse>0 else np.inf
    a,b=psnr(med),psnr(cla);w=a/(a+b+1e-8) if np.isfinite([a,b]).all() and a+b>0 else .5
    return np.clip(w*med+(1-w)*cla,0,255).astype('uint8')
class LeafData(Dataset):
    def __init__(self,root,rows,train=False,raw=False,mask_root=None):
        self.root=Path(root);self.rows=rows;self.train=train;self.raw=raw;self.mask_root=Path(mask_root) if mask_root else None
    def __len__(self):return len(self.rows)
    def __getitem__(self,i):
        r=self.rows[i];im=Image.open(self.root/r['path']).convert('RGB').resize((224,224))
        if not self.raw:im=Image.fromarray(enhance(np.asarray(im)))
        mask=None
        if self.mask_root is not None:
            mask=Image.open(self.mask_root/r['mask']).convert('L').resize((224,224),Image.Resampling.NEAREST)
        if self.train:
            if random.random()<.5:im=TF.hflip(im);mask=TF.hflip(mask) if mask is not None else None
            angle=random.uniform(-15,15);scale=random.uniform(.9,1.1)
            im=TF.affine(im,angle,[0,0],scale,[0,0],interpolation=TF.InterpolationMode.BILINEAR)
            if mask is not None:mask=TF.affine(mask,angle,[0,0],scale,[0,0],interpolation=TF.InterpolationMode.NEAREST)
            im=TF.adjust_brightness(im,random.uniform(.85,1.15))
        x=TF.to_tensor(im);x=TF.normalize(x,[.485,.456,.406],[.229,.224,.225])
        return x,(TF.to_tensor(mask)>.5).float() if mask is not None else int(r['label'])
def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed);torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
def load_model(path,device):
    ck=torch.load(path,map_location=device,weights_only=True);kind=ck['kind']
    if kind=='seg':m=ISegN()
    elif kind=='baseline':
        import timm
        m=timm.create_model(ck['arch'],pretrained=False,num_classes=12)
    else:m=GhostNet(ck['width'],ck['attention'])
    m.load_state_dict(ck['model']);return m.to(device).eval(),ck
def main():
    p=argparse.ArgumentParser();p.add_argument('kind',choices=['seg','teacher','student','baseline']);p.add_argument('--root',required=True);p.add_argument('--manifest',required=True);p.add_argument('--out',required=True);p.add_argument('--masks');p.add_argument('--teacher');p.add_argument('--segmenter');p.add_argument('--mode',choices=['supervised','logit','feature','lesion','context','sakd'],default='sakd');p.add_argument('--width',type=float,choices=[.5,.75,1.],default=.75);p.add_argument('--no-attention',action='store_true');p.add_argument('--raw',action='store_true');p.add_argument('--arch',default='resnet50');p.add_argument('--epochs',type=int,default=100);p.add_argument('--batch',type=int,default=32);p.add_argument('--seed',type=int,default=42);p.add_argument('--workers',type=int,default=0);p.add_argument('--weights',nargs=4,type=float,default=[1,1,1,1]);p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu');a=p.parse_args();seed_all(a.seed)
    rows=read_rows(a.manifest);tr=[r for r in rows if r['split']=='train'];va=[r for r in rows if r['split']=='val'];assert tr and va
    if a.kind=='seg' and not a.masks:raise ValueError('Verified binary reference masks and mask manifest required')
    if a.kind=='seg':
        # mask manifest must include path, mask, label, group_id, split tied to audited PlantVillage splits.
        if not all(r.get('mask') for r in tr+va):raise ValueError('Missing mask field')
        model=ISegN();meta={'kind':'seg','raw':a.raw}
    elif a.kind=='baseline':
        import timm
        model=timm.create_model(a.arch,pretrained=False,num_classes=12);meta={'kind':'baseline','arch':a.arch,'raw':a.raw}
    else:
        width=1. if a.kind=='teacher' else a.width;att=a.kind=='teacher' and not a.no_attention
        model=GhostNet(width,att);meta={'kind':a.kind,'width':width,'attention':att,'raw':a.raw}
    device=a.device;model=model.to(device);teacher=seg=projection=None
    if a.kind=='student' and a.mode!='supervised':
        if not a.teacher:raise ValueError('Teacher checkpoint required')
        teacher,tc=load_model(a.teacher,device)
        if tc['raw']!=a.raw:raise ValueError('Teacher preprocessing mismatch')
        teacher.requires_grad_(False)
        if a.mode!='logit':projection=nn.Conv2d(model.feature_channels,teacher.feature_channels,1).to(device)
        if a.mode in ('lesion','context','sakd'):
            if not a.segmenter:raise ValueError('Trained segmentation checkpoint required')
            seg,sc=load_model(a.segmenter,device);seg.requires_grad_(False)
            if sc['raw']!=a.raw:raise ValueError('Segmentation preprocessing mismatch')
    trd=LeafData(a.root,tr,True,a.raw,a.masks);vad=LeafData(a.root,va,False,a.raw,a.masks)
    train=DataLoader(trd,batch_size=a.batch,shuffle=True,num_workers=a.workers);val=DataLoader(vad,batch_size=a.batch,num_workers=a.workers)
    if a.kind!='seg':
        cnt=np.bincount([int(r['label']) for r in tr],minlength=12)
        if min(cnt)==0:raise ValueError('Training data must contain all classes')
        ce=nn.CrossEntropyLoss(weight=torch.tensor(cnt.sum()/(12*cnt),dtype=torch.float32,device=device))
    params=list(model.parameters())+(list(projection.parameters()) if projection is not None else [])
    opt=torch.optim.AdamW(params,lr=.001,weight_decay=.0001);sch=torch.optim.lr_scheduler.CosineAnnealingLR(opt,a.epochs)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    meta.update(seed=a.seed,manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),mode=a.mode)
    (out/'config.json').write_text(json.dumps(vars(a),indent=2));best=-float('inf');bad=0
    for epoch in range(a.epochs):
        model.train()
        for x,y in train:
            x,y=x.to(device),y.to(device);opt.zero_grad()
            if a.kind=='seg':loss=seg_loss(model(x),y)
            elif teacher is None:loss=ce(model(x),y)
            else:
                z,sf=model(x,True)
                with torch.no_grad():
                    tz,tf=teacher(x,True);mask=seg(x).sigmoid() if seg else torch.zeros_like(x[:,:1])
                healthy=torch.isin(y,torch.tensor(HEALTHY,device=device))
                loss=kd_loss(z,y,z,tz,tf,projection(sf) if projection is not None else sf,mask,healthy,ce,mode=a.mode,weights=a.weights)
            loss.backward();opt.step()
        sch.step();model.eval();yt=[];yp=[];dice=[]
        with torch.no_grad():
            for x,y in val:
                z=model(x.to(device))
                if a.kind=='seg':
                    b=(z.sigmoid().cpu()>=.5).float();i=(b*y).sum((1,2,3));d=(b+y).sum((1,2,3));dice.extend(((2*i+1e-8)/(d+1e-8)).tolist())
                else:yt.extend(y.tolist());yp.extend(z.argmax(1).cpu().tolist())
        score=float(np.mean(dice)) if a.kind=='seg' else f1_score(yt,yp,labels=list(range(12)),average='macro',zero_division=0)
        with (out/'history.jsonl').open('a') as f:f.write(json.dumps({'epoch':epoch+1,'validation_score':score})+'\n')
        print(epoch+1,score,flush=True)
        if score>best:
            best=score;bad=0;torch.save({**meta,'model':model.state_dict(),'val_score':score},out/'best.pt')
        else:bad+=1
        if bad>=10:break
if __name__=='__main__':main()
