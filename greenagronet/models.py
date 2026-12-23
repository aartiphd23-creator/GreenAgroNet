import torch
from torch import nn
import torch.nn.functional as F
import math
def ch(n,w):return max(4,int(n*w+2)//4*4)
def conv(a,b,k=1,s=1,g=1,act=True):
    layers=[nn.Conv2d(a,b,k,s,k//2,groups=g,bias=False),nn.BatchNorm2d(b)]
    if act:layers.append(nn.ReLU(inplace=True))
    return nn.Sequential(*layers)
class Ghost(nn.Module):
    def __init__(self,a,b,act=True):
        super().__init__();m=math.ceil(b/2);self.b=b
        self.primary=conv(a,m,act=act);self.cheap=conv(m,m,3,g=m,act=act)
    def forward(self,x):
        x=self.primary(x);return torch.cat([x,self.cheap(x)],1)[:,:self.b]
class SE(nn.Module):
    def __init__(self,c):
        super().__init__();self.net=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(c,max(4,c//4),1),nn.ReLU(),nn.Conv2d(max(4,c//4),c,1),nn.Hardsigmoid())
    def forward(self,x):return x*self.net(x)
class Bottleneck(nn.Module):
    def __init__(self,a,m,b,k,s,se):
        super().__init__();self.body=nn.Sequential(Ghost(a,m),conv(m,m,k,s,m,False) if s>1 else nn.Identity(),SE(m) if se else nn.Identity(),Ghost(m,b,False))
        self.skip=nn.Identity() if a==b and s==1 else nn.Sequential(conv(a,a,k,s,a,False),conv(a,b,act=False))
    def forward(self,x):return self.body(x)+self.skip(x)
class CBAM(nn.Module):
    def __init__(self,c):
        super().__init__();self.mlp=nn.Sequential(nn.Conv2d(c,max(4,c//16),1),nn.ReLU(),nn.Conv2d(max(4,c//16),c,1));self.spatial=nn.Conv2d(2,1,7,padding=3)
    def forward(self,x):
        x=x*torch.sigmoid(self.mlp(x.mean((2,3),keepdim=True))+self.mlp(x.amax((2,3),keepdim=True)))
        return x*torch.sigmoid(self.spatial(torch.cat([x.mean(1,keepdim=True),x.amax(1,keepdim=True)],1)))
class GhostNet(nn.Module):
    def __init__(self,width=1.,attention=False,nclasses=12):
        super().__init__()
        specs=[(3,16,16,0,1),(3,48,24,0,2),(3,72,24,0,1),(5,72,40,1,2),(5,120,40,1,1),(3,240,80,0,2),(3,200,80,0,1),(3,184,80,0,1),(3,184,80,0,1),(3,480,112,1,1),(3,672,112,1,1),(5,672,160,1,2),(5,960,160,0,1),(5,960,160,1,1),(5,960,160,0,1),(5,960,160,1,1)]
        a=ch(16,width);self.stem=conv(3,a,3,2)
        blocks=[]
        for k,m,b,se,s in specs:
            b=ch(b,width);blocks.append(Bottleneck(a,ch(m,width),b,k,s,se));a=b
        self.blocks=nn.Sequential(*blocks);self.feature_channels=ch(960,width)
        self.features=conv(a,self.feature_channels)
        self.attention=CBAM(self.feature_channels) if attention else nn.Identity()
        self.head=nn.Sequential(nn.AdaptiveAvgPool2d(1),nn.Conv2d(self.feature_channels,1280,1),nn.ReLU(),nn.Flatten(),nn.Dropout(.2),nn.Linear(1280,nclasses))
    def forward(self,x,return_features=False):
        f=self.attention(self.features(self.blocks(self.stem(x))))
        z=self.head(f);return (z,f) if return_features else z
class ISegN(nn.Module):
    """SegNet-style max-pooling indices with multiscale residual context and attention."""
    def __init__(self):
        super().__init__();self.e1=nn.Sequential(conv(3,32,3),conv(32,32,3));self.e2=nn.Sequential(conv(32,64,3),conv(64,64,3))
        self.ctx=nn.ModuleList([nn.Conv2d(64,64,3,padding=d,dilation=d) for d in (1,2,4)])
        self.att=CBAM(64);self.d2=nn.Sequential(conv(64,64,3),conv(64,32,3));self.d1=nn.Sequential(conv(32,32,3),nn.Conv2d(32,1,1))
    def forward(self,x):
        a=self.e1(x);p,i=F.max_pool2d(a,2,return_indices=True);b=self.e2(p);q,j=F.max_pool2d(b,2,return_indices=True)
        q=self.att(q+sum(F.relu(m(q)) for m in self.ctx)/3)
        q=self.d2(F.max_unpool2d(q,j,2,output_size=b.shape))
        return self.d1(F.max_unpool2d(q,i,2,output_size=a.shape))
def seg_loss(logit,mask):
    p=logit.sigmoid();inter=(p*mask).sum((1,2,3));den=(p+mask).sum((1,2,3))
    return F.binary_cross_entropy_with_logits(logit,mask)+(1-((2*inter+1)/(den+1))).mean()
def kd_loss(z,y,sz,tz,tf,sf,mask,healthy,ce,T=4.,mode='sakd',weights=(1.,1.,1.,1.)):
    base=ce(sz,y)
    if mode=='supervised':return base
    kl=F.kl_div(F.log_softmax(sz/T,dim=1),F.softmax(tz/T,dim=1),reduction='batchmean')*T*T
    loss=weights[0]*base+weights[1]*kl
    if mode=='logit':return loss
    sf=F.interpolate(sf,tf.shape[-2:],mode='bilinear',align_corners=False)
    err=(tf-sf).pow(2).mean(1,keepdim=True)
    if mode=='feature':return loss+weights[2]*err.mean()
    mask=F.interpolate(mask,tf.shape[-2:],mode='bilinear',align_corners=False).clamp(0,1)
    mask=mask*(~healthy)[:,None,None,None]
    p=mask.clamp(1e-6,1-1e-6);conf=1+(p*p.log()+(1-p)*(1-p).log())/math.log(2)
    if mode in ('lesion','context'):conf=torch.ones_like(conf)
    def weighted(w):return ((err*w).sum((1,2,3))/(w.sum((1,2,3))+1e-8)).mean()
    loss=loss+weights[2]*weighted(mask*conf)
    if mode!='lesion':loss=loss+weights[3]*weighted((1-mask)*conf)
    return loss
