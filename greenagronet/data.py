import argparse, csv, hashlib, json, random
from pathlib import Path
import numpy as np
from PIL import Image
from sklearn.model_selection import StratifiedGroupKFold, GroupShuffleSplit
CLASSES = ['Apple___Apple_scab','Apple___Black_rot','Apple___Cedar_apple_rust','Apple___healthy',
'Grape___Black_rot','Grape___Esca_(Black_Measles)','Grape___Leaf_blight_(Isariopsis_Leaf_Spot)','Grape___healthy',
'Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot','Corn_(maize)___Common_rust_',
'Corn_(maize)___Northern_Leaf_Blight','Corn_(maize)___healthy']
HEALTHY=(3,7,11)
EXT={'.jpg','.jpeg','.png','.bmp','.webp'}
def read_rows(path):
    with open(path,newline='',encoding='utf8') as f:return list(csv.DictReader(f))
def write_rows(path, rows):
    if not rows:raise ValueError('No rows to write')
    p=Path(path);p.parent.mkdir(parents=True,exist_ok=True)
    with p.open('w',newline='',encoding='utf8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def hashes(path):
    with Image.open(path) as im:
        im=im.convert('RGB'); exact=hashlib.sha256(str(im.size).encode()+im.tobytes()).hexdigest()
        a=np.asarray(im.convert('L').resize((9,8)))
    h=0
    for bit in (a[:,1:]>a[:,:-1]).flatten():h=(h<<1)|int(bit)
    return exact,h
class BK:
    def __init__(self):self.root=None
    def add(self,h,i):
        node=[h,i,{}]
        if self.root is None:self.root=node;return
        cur=self.root
        while True:
            d=(cur[0]^h).bit_count()
            if d not in cur[2]:cur[2][d]=node;return
            cur=cur[2][d]
    def find(self,h,r):
        if self.root is None:return []
        out=[];todo=[self.root]
        while todo:
            v,i,children=todo.pop();d=(v^h).bit_count()
            if d<=r:out.append(i)
            todo.extend(n for k,n in children.items() if d-r<=k<=d+r)
        return out
def audit(root,out,groups=None,seed=42,radius=3):
    root=Path(root).resolve()
    grouping={r['path']:r['group_id'] for r in read_rows(groups)} if groups else {}
    rows=[];parents=[];seen={};known={};tree=BK()
    def find(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    def union(a,b):
        a,b=find(a),find(b);parents[b]=a
    for label,name in enumerate(CLASSES):
        folder=root/name
        if not folder.is_dir():raise ValueError(f'Missing class folder {folder}')
        for p in sorted(folder.rglob('*')):
            if p.suffix.lower() not in EXT:continue
            exact,h=hashes(p);rel=p.relative_to(root).as_posix()
            if exact in seen:
                prev=seen[exact]
                if rows[prev]['label']!=label:raise ValueError(f'Identical image with conflicting classes: {rel}')
                # Preserve group links even if exact duplicate is removed.
                key=grouping.get(rel)
                if key:
                    if key in known:union(prev,known[key])
                    known[key]=prev
                continue
            i=len(rows);parents.append(i);seen[exact]=i
            rows.append(dict(path=rel,label=label,class_name=name,group_id='',split='',sha256=exact))
            key=grouping.get(rel)
            if key:
                if key in known:union(i,known[key])
                known[key]=i
            for j in tree.find(h,radius):union(i,j)
            tree.add(h,i)
    y=np.array([r['label'] for r in rows]);g=np.array([find(i) for i in range(len(rows))])
    # 20 group-aware folds; 3 val, 3 test, 14 train. Actual image ratios are audited.
    fold=np.full(len(rows),-1)
    for j,(_,idx) in enumerate(StratifiedGroupKFold(n_splits=20,shuffle=True,random_state=seed).split(np.zeros(len(y)),y,g)):fold[idx]=j
    for i,r in enumerate(rows):r['group_id']=str(g[i]);r['split']='test' if fold[i]<3 else 'val' if fold[i]<6 else 'train'
    counts={s:{c:sum(r['split']==s and r['class_name']==c for r in rows) for c in CLASSES} for s in ['train','val','test']}
    if any(n==0 for c in counts.values() for n in c.values()):raise ValueError('Class missing in split; review groups and revise development protocol before training.')
    write_rows(out,rows);Path(str(out)+'.audit.json').write_text(json.dumps({'split_seed':seed,'near_duplicate_dhash_radius':radius,'source_groups_supplied':bool(groups),'counts':counts},indent=2))
def main():
    p=argparse.ArgumentParser();p.add_argument('--root',required=True);p.add_argument('--out',required=True);p.add_argument('--groups');p.add_argument('--seed',type=int,default=42);a=p.parse_args();audit(a.root,a.out,a.groups,a.seed)
if __name__=='__main__':main()
