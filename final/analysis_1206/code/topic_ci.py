import sys, numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]
p = pd.read_csv(src)
labels = sorted(p.label.unique()); K=len(labels); idx={l:i for i,l in enumerate(labels)}
y = p.label.map(idx).values; n=len(y)
B=1000; rng=np.random.default_rng(42)
W = rng.multinomial(n, np.ones(n)/n, size=B).astype(float)  # B x n bootstrap weights (paired)
def f1_per_class(pred, w):
    # w: (B,n) or (n,)
    w = np.atleast_2d(w); res=np.zeros((w.shape[0],K))
    for c in range(K):
        tp=(w*((y==c)&(pred==c))).sum(1); fp=(w*((y!=c)&(pred==c))).sum(1); fn=(w*((y==c)&(pred!=c))).sum(1)
        d=2*tp+fp+fn; res[:,c]=np.where(d>0,2*tp/np.maximum(d,1e-12),0)
    return res
rows=[]
for L in [8,16,32,64,128,256,510]:
    t = p[f'text_{L}'].map(idx).values
    ft = f1_per_class(t, np.ones(n))[0]; bt = f1_per_class(t, W)
    for enc,col in [('ResNet-50','resnet'),('CLIP ViT-B/32','clip')]:
        m = p[f'{col}_{L}'].map(idx).values
        fm = f1_per_class(m, np.ones(n))[0]; bm = f1_per_class(m, W)
        d=(bm-bt)*100
        for c,l in enumerate(labels):
            mask=y==c
            rows.append(dict(encoder=enc,tokens=L,topic=l,n_topic=int(mask.sum()),
              text_f1=round(ft[c],4),mm_f1=round(fm[c],4),delta_points=round((fm[c]-ft[c])*100,2),
              ci_low=round(np.percentile(d[:,c],2.5),2),ci_high=round(np.percentile(d[:,c],97.5),2),
              improved=int(((t!=c)&(m==c)&mask).sum()),worsened=int(((t==c)&(m!=c)&mask).sum())))
df=pd.DataFrame(rows)
df['ci_excludes_0']=(df.ci_low>0)|(df.ci_high<0)
df.to_csv(out,index=False,encoding='utf-8-sig')
