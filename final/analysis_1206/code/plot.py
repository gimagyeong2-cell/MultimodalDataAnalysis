import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='Noto Sans CJK KR'
INK='#1E1E22'; MUTED='#5B6475'; BLUE='#257de0'; ORANGE='#E8692A'
w=pd.read_csv('주제별_CLIP-ResNet_차이.csv',index_col=0)
fig,ax=plt.subplots(figsize=(8.2,5.4),dpi=200)
for t,r in w.iterrows():
    ax.annotate('',xy=(r.imgF1_CLIP,r.contrib_CLIP),xytext=(r.imgF1_ResNet,r.contrib_ResNet),
        arrowprops=dict(arrowstyle='-|>',color='#C9C6D0',lw=1.1,shrinkA=4,shrinkB=4,mutation_scale=9),zorder=1)
ax.scatter(w.imgF1_ResNet,w.contrib_ResNet,color=BLUE,s=42,edgecolor='white',lw=1,zorder=3,label='ResNet-50')
ax.scatter(w.imgF1_CLIP,w.contrib_CLIP,color=ORANGE,marker='s',s=40,edgecolor='white',lw=1,zorder=3,label='CLIP')
lab={'Education':(6,4),'Art & Design':(6,-10),'Movies':(6,-4),'Automobiles':(-8,-14),'Global Business':(6,-4),'Your Money':(6,-2),'Sports':(-10,8)}
for t,(dx,dy) in lab.items():
    r=w.loc[t]; ax.annotate(t,(r.imgF1_CLIP,r.contrib_CLIP),xytext=(dx,dy),textcoords='offset points',fontsize=10.5,color=INK,ha='left' if dx>0 else 'right')
ax.axhline(0,color=MUTED,lw=0.9)
ax.set_xlabel('사진만으로 분류한 주제별 F1',fontsize=12,color=MUTED)
ax.set_ylabel('8토큰 이미지 기여도 (점)',fontsize=12,color=MUTED)
ax.tick_params(labelsize=11,colors=INK,length=0)
ax.grid(color='#ECEAE3',lw=0.8); ax.set_axisbelow(True)
for sp in ['top','right','left']: ax.spines[sp].set_visible(False)
ax.spines['bottom'].set_color('#C9C6BC')
ax.set_title('사진만으로 잘 맞히는 주제일수록 기여도가 크다 (24개 주제, 화살표: ResNet → CLIP)',fontsize=12.5,color=INK,loc='left',pad=10)
ax.legend(frameon=False,fontsize=11,loc='upper left')
plt.tight_layout(); plt.savefig('주제별_사진만F1_vs_기여도.png')
