import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams['font.family']='Noto Sans CJK KR'
c=pd.read_csv('길이별_기여도_보명통일.csv'); Ls=[8,16,32,64,128,256,510]; x=np.arange(7)
fig,ax=plt.subplots(figsize=(11,6),dpi=200)
for enc,col,mk,lab in [('ResNet-50','#257de0','o','ResNet-50 (이미지만 F1 0.332) → 128토큰'),('CLIP ViT-B/32','#f47230','s','CLIP ViT-B/32 (이미지만 F1 0.538) → 256토큰')]:
    s=c[c.encoder==enc]
    ax.fill_between(x,s.ci_low,s.ci_high,color=col,alpha=0.15,lw=0)
    ax.plot(x,s.delta_points,color=col,lw=2,marker=mk,ms=7,mec='white',mew=1.2,label=lab)
ax.axhline(0,color='#555',lw=1)
ax.set_xticks(x); ax.set_xticklabels(Ls); ax.set_xlabel('본문 앞에서부터 자른 토큰 수',fontsize=11)
ax.set_ylabel('이미지 기여도 (Macro-F1 차이, 점)',fontsize=11)
ax.set_title('같은 기준(late fusion)으로 본 ResNet-50 vs CLIP',fontsize=14,loc='left',pad=26)
ax.text(0,1.008,'검증 2,324개 · paired bootstrap 1,000회 95% 구간 · 텍스트 기준선과 ResNet은 보명 results_v2',transform=ax.transAxes,fontsize=9.5,color='#666')
ax.grid(axis='y',color='#e5e5e5',lw=0.8); ax.set_axisbelow(True)
for sp in ['top','right']: ax.spines[sp].set_visible(False)
ax.legend(frameon=False,fontsize=10.5,loc='upper right')
plt.tight_layout(); plt.savefig('clip_resnet_curve_보명통일.png')
