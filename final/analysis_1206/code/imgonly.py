import numpy as np, pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from scipy.stats import spearmanr, pearsonr
z=np.load('../../evaluation/clip_curve_outputs/clip_features_3bb282f5996b882d.npz')
ids=pd.read_csv('../../evaluation/clip_curve_outputs/ids_clip_train_val.csv')
F=pd.DataFrame(z['features'],index=z['article_ids'])
u=pd.read_csv('./validation_predictions_unified.csv')
tr=ids[ids.split=='train']; s=StandardScaler().fit(F.loc[tr.article_id].values)
m=LogisticRegression(C=0.003,max_iter=3000).fit(s.transform(F.loc[tr.article_id].values),tr.label.values)
u['image_clip']=m.predict(s.transform(F.loc[u.article_id].values))
labels=sorted(u.label.unique()); y=u.label.values
B=1000; rng=np.random.default_rng(42); I=rng.integers(0,len(y),size=(B,len(y)))
def perclass(pred,idx=None):
    yy=y if idx is None else y[idx]; pp=pred if idx is None else pred[idx]
    return f1_score(yy,pp,labels=labels,average=None,zero_division=0)
rows=[]
for enc,col in [('ResNet-50','image_resnet'),('CLIP ViT-B/32','image_clip')]:
    p=u[col].values; f=perclass(p); b=np.array([perclass(p,i) for i in I])
    for k,l in enumerate(labels):
        rows.append(dict(encoder=enc,topic=l,image_only_f1=round(f[k],3),ci_low=round(np.percentile(b[:,k],2.5),3),ci_high=round(np.percentile(b[:,k],97.5),3)))
io=pd.DataFrame(rows)
t=pd.read_csv('./주제별_기여도_구간_보명통일.csv'); t=t[t.tokens==8][['encoder','topic','n_topic','delta_points','ci_low','ci_high']].rename(columns={'ci_low':'contrib_low','ci_high':'contrib_high','delta_points':'contrib_8tok'})
d=io.merge(t,on=['encoder','topic'])
d.to_csv('주제별_사진만F1_vs_기여도.csv',index=False,encoding='utf-8-sig')
for enc in d.encoder.unique():
    x=d[d.encoder==enc]; print(enc,'macro',round(x.image_only_f1.mean(),3),'spearman',spearmanr(x.image_only_f1,x.contrib_8tok)[0].round(2),'pearson',pearsonr(x.image_only_f1,x.contrib_8tok)[0].round(2))
w=d.pivot(index='topic',columns='encoder',values=['image_only_f1','contrib_8tok'])
w.columns=['imgF1_CLIP','imgF1_ResNet','contrib_CLIP','contrib_ResNet']
w['d_img']=(w.imgF1_CLIP-w.imgF1_ResNet)*100; w['d_contrib']=w.contrib_CLIP-w.contrib_ResNet
print('diff spearman',round(spearmanr(w.d_img,w.d_contrib)[0],2),'pearson',round(pearsonr(w.d_img,w.d_contrib)[0],2))
print(w.round(2).sort_values('d_contrib',ascending=False).to_string())
w.round(3).to_csv('주제별_CLIP-ResNet_차이.csv',encoding='utf-8-sig')
