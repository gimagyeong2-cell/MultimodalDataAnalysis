import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='Noto Sans CJK KR'
INK='#1E1E22'; MUTED='#5B6475'; PURPLE='#6264C2'
w=pd.read_csv('주제별_CLIP-ResNet_차이.csv',index_col=0)
fig,ax=plt.subplots(figsize=(7.6,5.0),dpi=200)
ax.scatter(w.d_img,w.d_contrib,color=PURPLE,s=48,edgecolor='white',lw=1,zorder=3)
b=np.polyfit(w.d_img,w.d_contrib,1); xs=np.linspace(0,40,50)
ax.plot(xs,np.polyval(b,xs),color='#A3A5E3',lw=1.6,ls=(0,(4,3)),zorder=2)
lab={'Education':(-6,6,'right'),'Art & Design':(6,-12,'left'),'Theater':(-6,6,'right'),'Movies':(6,2,'left'),'Global Business':(-6,8,'right'),'Automobiles':(6,-4,'left'),'Your Money':(6,-4,'left'),'Style':(6,4,'left'),'Fashion & Style':(-6,6,'right')}
for t,(dx,dy,ha) in lab.items():
    r=w.loc[t]; ax.annotate(t,(r.d_img,r.d_contrib),xytext=(dx,dy),textcoords='offset points',fontsize=11,color=INK,ha=ha)
ax.axhline(0,color=MUTED,lw=0.9)
ax.set_xlim(0,40); ax.set_xlabel('사진만 F1 차이 (CLIP − ResNet, 점)',fontsize=12,color=MUTED)
ax.set_ylabel('8토큰 기여도 차이 (CLIP − ResNet, 점)',fontsize=12,color=MUTED)
ax.tick_params(labelsize=11,colors=INK,length=0)
ax.grid(color='#ECEAE3',lw=0.8); ax.set_axisbelow(True)
for sp in ['top','right','left']: ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_color('#C9C6BC')
ax.text(0.98,0.04,'24개 주제 · 상관 r = 0.60 (Spearman 0.57)\n검증 2,324개, 주제당 약 100건',transform=ax.transAxes,ha='right',va='bottom',fontsize=10.5,color=MUTED)
plt.tight_layout(); plt.savefig('주제별_CLIP-ResNet_차이_산점도.png')
