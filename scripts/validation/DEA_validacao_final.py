from pathlib import Path
import numpy as np,pandas as pd
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
from itertools import combinations
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
P=Path(__file__).resolve().parents[2] / 'results'; O=P/'DEA_final';O.mkdir(exist_ok=True)
cols=['Gasto','Docentes_100','Aprovacao','Nao_abandono','Portugues','Matematica']; cases=['Manaus','Teresina','Curitiba','Porto Alegre','Fortaleza','Palmas']; rows=[]; allrows=[]
def lp(c,A,b,E,f,bounds=(0,None)):
 r=linprog(c,A_ub=A,b_ub=b,A_eq=E,b_eq=f,bounds=bounds,method='highs'); assert r.success,r.message;return r.x
for m,ys in [('M0',cols[2:]),('M1',cols[2:]),('M2',['Aprovacao','Portugues','Matematica']),('M3',cols[4:]),('M3_R',cols[4:])]:
 f=P/f'Resultados_{m}'/f'Resultados_{m}.xlsx';d=pd.read_excel(f,'Dados').set_index('Capital');e=pd.read_excel(f,'Eficiência').set_index('Capital');t=pd.read_excel(f,'Metas').pivot(index='Capital',columns='Indicador',values='Meta final').loc[d.index];c=cols[:2]+ys;sign=np.array([-1,-1]+[1]*len(ys));z=d[c].values*sign;lo=z.min(0);span=np.ptp(z,axis=0);q=(z-lo)/span;n=len(q)
 for i,name in enumerate(d.index):
  target=(t.loc[name,c].values*sign-lo)/span; l=lp(-q.sum(1),-q.T,-target+1e-9,np.ones((1,n)),[1]);gain=float((l@q-target).sum()); assert gain<1e-6,(m,name,gain)
  a={'Modelo':m,'Capital':name.split(':')[-1].strip(),'Eficiencia_pct':e.loc[name,'Eficiência %'],'Ganho_dominancia':gain,'Pareto_alvo':gain<1e-6};
  for k in c:a[k+'_observado']=d.loc[name,k];a[k+'_alvo']=t.loc[name,k];a[k+'_ajuste_pct']=100*(t.loc[name,k]/d.loc[name,k]-1)
  allrows.append(a)
# 3D radial math, normalized data, independent dominance
b=pd.read_excel(P/'Resultados_M0'/'Resultados_M0.xlsx','Dados');names=b.Capital.str.split(':').str[-1].str.strip().tolist();X=b[cols[:2]].values;Y=b.Matematica.values;n=len(Y);Z=np.c_[-X,Y];lo=Z.min(0);span=np.ptp(Z,axis=0);Q=(Z-lo)/span
for i,name in enumerate(names):
 a=X.T/X[i,:,None];v=Y/Y[i]; l=lp(np.r_[np.zeros(n),-1],np.vstack([np.c_[a,np.zeros(2)],np.r_[-v,1]]),[1,1,0],[np.r_[np.ones(n),0]],[1],[(0,None)]*n+[(1,None)]);phi=l[-1];w=lp(a.sum(0)-v,np.vstack([a,-v]),[1,1,-phi],[np.ones(n)],[1]);xt=w@X;yt=w@Y;target=(np.r_[-xt,yt]-lo)/span;u=lp(-Q.sum(1),-Q.T,-target+1e-9,[np.ones(n)],[1]);gain=(u@Q-target).sum();assert gain<1e-6
 rows.append(dict(Capital=name,Gasto=X[i,0],Docentes=X[i,1],Matematica=Y[i],Eficiencia_pct=100/phi,Gasto_alvo=xt[0],Docentes_alvo=xt[1],Matematica_alvo=yt,Gasto_folga_pct=100*(1-xt[0]/X[i,0]),Docentes_folga_pct=100*(1-xt[1]/X[i,1]),Ganho_dominancia=gain,Referencias='; '.join(f'{names[j]} ({w[j]:.3f})' for j in range(n) if w[j]>1e-7)))
r=pd.DataFrame(rows);r.to_csv(O/'M3D.csv',index=False);pd.DataFrame(allrows).to_csv(O/'Validacao_modelos.csv',index=False)
# Exact upper envelope on a bounded plotting box: clip disposal rays via adding box-corner extensions of each observation.
xmax=X[:,0].max()*1.03;dmax=X[:,1].max()*1.03;ymin=Y.min()-5
pts=np.array([[a,b,c] for x,d,y in np.c_[X,Y] for a in [x,xmax] for b in [d,dmax] for c in [y,ymin]])
scale=np.ptp(pts,axis=0);offset=pts.min(0);h=ConvexHull((pts-offset)/scale);fig=plt.figure(figsize=(11,7));ax=fig.add_subplot(projection='3d');seen=set();
for ids,eq in zip(h.simplices,h.equations):
 normal=eq[:3];
 if normal[2]<1e-8 or max(normal[:2])>1e-8:continue
 strong=max(normal[:2])< -1e-8;poly=pts[ids];ax.add_collection3d(Poly3DCollection([poly],facecolor='#14866d' if strong else '#e7aa56',alpha=.23,edgecolor='none'))
 # only actual facet boundary, not triangulation seams: group coplanar triangles below
 key=tuple(np.round(eq,7));seen.add(key)
for key in seen:
 eq=np.array(key);ids=np.where(abs(((pts-offset)/scale)@eq[:3]+eq[3])<2e-6)[0];p=np.unique(pts[ids],axis=0);q=(p-offset)/scale;_,_,vh=np.linalg.svd(q-q.mean(0));hh=ConvexHull((q-q.mean(0))@vh[:2].T);v=p[hh.vertices];v=np.vstack([v,v[0]]);ax.plot(*v.T,ls='--',color='#13795b' if max(eq[:2])< -1e-8 else '#b87922',lw=1.5)
ax.scatter(*np.c_[X,Y].T,color='gray',s=15);colors=['#2365aa','#a42c83','#b83232'];
for name,color in zip(['Teresina','Curitiba','Porto Alegre'],colors):
 t=r.set_index('Capital').loc[name];a=t[['Gasto','Docentes','Matematica']].values.astype(float);v=t[['Gasto_alvo','Docentes_alvo','Matematica_alvo']].values.astype(float);ax.quiver(*a,*(v-a),color=color,arrow_length_ratio=.09,lw=2);ax.scatter(*v,marker='X',color=color,s=60);ax.text(*a,name,color=color)
ax.set(xlabel='Gasto por aluno (R$)',ylabel='Docentes / 100 alunos',zlabel='Matemática',title='VRS 3D — faces superiores e alvos finais');ax.view_init(25,-62);fig.savefig(O/'M3D.png',dpi=200,bbox_inches='tight');plt.close(fig)
print(r[r.Capital.isin(cases)].to_string(index=False));print(pd.DataFrame(allrows).query('Capital in @cases').pivot(index='Capital',columns='Modelo',values='Eficiencia_pct'));print('validados',len(allrows)+len(rows))
