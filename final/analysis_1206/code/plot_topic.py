import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
plt.rcParams['font.family']='Noto Sans CJK KR'
df=pd.read_csv('주제별_기여도_구간_보명통일.csv'); d=df[df.tokens==8]
r=d[d.encoder=='ResNet-50'].set_index('topic'); c=d[d.encoder=='CLIP ViT-B/32'].set_index('topic')
order=r.sort_values('delta_points').index
y=np.arange(len(order))
fig,ax=plt.subplots(figsize=(11,9),dpi=200)
for s,col,off,lab,mk in [(r,'#257de0',-0.17,'ResNet-50','o'),(c,'#f47230',0.17,'CLIP ViT-B/32','s')]:
    s=s.loc[order]
    ax.hlines(y+off,s.ci_low,s.ci_high,color=col,lw=2)
    ax.scatter(s.delta_points,y+off,color=col,s=40,marker=mk,zorder=3,edgecolor='white',linewidth=1.2,label=lab)
ax.axvline(0,color='#555',lw=1)
ax.set_yticks(y); ax.set_yticklabels([f"{t} (n={int(r.loc[t,'n_topic'])})" for t in order],fontsize=10)
ax.set_xlabel('이미지 기여도 (주제별 F1 차이, 점)',fontsize=11)
ax.set_title('주제별 이미지 기여도와 95% 구간 · 8토큰 late fusion',fontsize=14,loc='left',pad=26)
ax.text(0,1.008,'검증 2,324개 · paired bootstrap 1,000회 · ResNet 기여도 순으로 정렬',transform=ax.transAxes,fontsize=9.5,color='#666')
ax.grid(axis='x',color='#e5e5e5',lw=0.8); ax.set_axisbelow(True)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
ax.legend(loc='lower right',frameon=False,fontsize=10)
ax.set_ylim(-0.7,len(order)-0.3)
plt.tight_layout(); plt.savefig('주제별_기여도_8토큰_보명통일.png')
