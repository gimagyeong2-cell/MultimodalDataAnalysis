import numpy as np, pandas as pd
from sklearn.metrics import f1_score
R='../../results_v2/preds/'
h=pd.read_csv('../../evaluation/clip_curve_outputs/validation_predictions.csv')
labels=sorted(h.label.unique()); idx={l:i for i,l in enumerate(labels)}
Ls=[8,16,32,64,128,256,510]
m=pd.DataFrame({'article_id':h.article_id,'label':h.label})
for L in Ls:
    m[f'text_{L}']=[labels[i] for i in np.load(R+f'text_front_{L}.npy')]      # 보명
    m[f'resnet_{L}']=[labels[i] for i in np.load(R+f'mm_front_{L}_late.npy')] # 보명
    m[f'clip_{L}']=h[f'clip_{L}']                                              # 하경
m['image_resnet']=[labels[i] for i in np.load(R+'image_only.npy')]
m.to_csv('validation_predictions_unified.csv',index=False,encoding='utf-8-sig')
# curve with one paired bootstrap (1000, seed 42)
y=m.label.map(idx).values; n=len(y); B=1000; rng=np.random.default_rng(42)
I=rng.integers(0,n,size=(B,n))
def mf1(a,b): return f1_score(a,b,average='macro',labels=range(len(labels)),zero_division=0)
rows=[]; diff=[]
for L in Ls:
    t=m[f'text_{L}'].map(idx).values; r=m[f'resnet_{L}'].map(idx).values; c=m[f'clip_{L}'].map(idx).values
    ft,fr,fc=mf1(y,t),mf1(y,r),mf1(y,c)
    bt=np.array([mf1(y[i],t[i]) for i in I]); br=np.array([mf1(y[i],r[i]) for i in I]); bc=np.array([mf1(y[i],c[i]) for i in I])
    for enc,f,b,p in [('ResNet-50',fr,br,r),('CLIP ViT-B/32',fc,bc,c)]:
        d=(b-bt)*100
        rows.append(dict(encoder=enc,tokens=L,text_f1=round(ft,4),mm_f1=round(f,4),delta_points=round((f-ft)*100,2),
            ci_low=round(np.percentile(d,2.5),2),ci_high=round(np.percentile(d,97.5),2),
            improved=int(((t!=y)&(p==y)).sum()),worsened=int(((t==y)&(p!=y)).sum())))
    d=(bc-br)*100
    diff.append(dict(tokens=L,clip_minus_resnet=round((fc-fr)*100,2),ci_low=round(np.percentile(d,2.5),2),ci_high=round(np.percentile(d,97.5),2)))
pd.DataFrame(rows).to_csv('길이별_기여도_보명통일.csv',index=False,encoding='utf-8-sig')
pd.DataFrame(diff).to_csv('CLIP-ResNet_차이_보명통일.csv',index=False,encoding='utf-8-sig')
