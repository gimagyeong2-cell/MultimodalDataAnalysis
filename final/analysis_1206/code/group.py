import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
z=np.load('../../evaluation/clip_curve_outputs/clip_features_3bb282f5996b882d.npz')
ids=pd.read_csv('../../evaluation/clip_curve_outputs/ids_clip_train_val.csv')
F=pd.DataFrame(z['features'],index=z['article_ids'])
u=pd.read_csv('./validation_predictions_unified.csv')
tr=ids[ids.split=='train']; 
Xtr=F.loc[tr.article_id].values; ytr=tr.label.values; Xva=F.loc[u.article_id].values
for scale in [False,True]:
    a,b=(Xtr,Xva)
    if scale: s=StandardScaler().fit(Xtr); a,b=s.transform(Xtr),s.transform(Xva)
    m=LogisticRegression(C=0.003,max_iter=3000).fit(a,ytr); p=m.predict(b)
    print('scale',scale,'clip image-only F1',round(f1_score(u.label,p,average='macro'),4))
    if scale: u['image_clip']=p
print('resnet image-only F1',round(f1_score(u.label,u.image_resnet,average='macro'),4))
rows=[]
for enc,img,col in [('ResNet-50','image_resnet','resnet'),('CLIP ViT-B/32','image_clip','clip')]:
    ok=(u[img]==u.label)
    for L in [8,16,32,64,128,256,510]:
        t=u[f'text_{L}']==u.label; m=u[f'{col}_{L}']==u.label
        for g,mask in [('사진만으로 맞힘',ok),('사진만으로 틀림',~ok)]:
            imp=int((~t&m&mask).sum()); wor=int((t&~m&mask).sum())
            rows.append(dict(encoder=enc,tokens=L,group=g,n=int(mask.sum()),improved=imp,worsened=wor,net=imp-wor))
r=pd.DataFrame(rows); r.to_csv('사진식별가능성별_개선악화.csv',index=False,encoding='utf-8-sig')
print(r[r.tokens.isin([8,32,128])].to_string(index=False))
