"""Validação geométrica VRS. Requer numpy, scipy, pandas, openpyxl.
Não reotimiza M0/M1; usa LPs auxiliares de dominância e suporte.
Saídas CSV (Excel brasileiro: separador ;, decimal ,).
"""
from pathlib import Path
from itertools import combinations
import numpy as np
import pandas as pd
from scipy.optimize import linprog
from scipy.spatial import ConvexHull
B=Path(__file__).resolve().parents[2] / 'results'
O=B/'Resultados_M1_3'; O.mkdir(exist_ok=True)
C=['Gasto','Docentes_100','Aprovacao','Nao_abandono','Portugues','Matematica']
S=np.array([-1,-1,1,1,1,1]); T=1e-7

def save(name,rows):
    pd.DataFrame(rows).to_csv(O/(name+'.csv'),sep=';',decimal=',',index=False,encoding='utf-8-sig')

def main():
    d=pd.read_excel(B/'Resultados_M1_1'/'Resultados_M1_1.xlsx','Dados'); names=d.Capital.tolist(); raw=d[C].to_numpy(float)
    d0=pd.read_excel(B/'Resultados_M0'/'Resultados_M0.xlsx','Dados').set_index('Capital').loc[names,C]
    assert np.allclose(raw,d0.to_numpy(float),rtol=1e-10,atol=1e-10),'Bases diferentes'
    b=raw*S; lo=b.min(0); span=np.ptp(b,axis=0); assert min(span)>0
    q=(b-lo)/span; n,k=q.shape
    def dominance(z):
        # max sum(q^T lambda-z), subject to q^T lambda >= z
        r=linprog(-q.sum(1),A_ub=-q.T,b_ub=-z,A_eq=np.ones((1,n)),b_eq=[1],bounds=(0,None),method='highs')
        if not r.success: return np.nan
        return max(0.,float(-r.fun-z.sum()))
    def support(ids):
        a=q[ids[0]]; dif=q-a
        r=linprog(np.r_[np.zeros(k),-1],A_ub=np.vstack([np.c_[dif,np.zeros(n)],np.c_[-np.eye(k),np.ones(k)]]),b_ub=np.zeros(n+k),A_eq=np.vstack([np.r_[np.ones(k),0],np.c_[dif[list(ids)],np.zeros(len(ids))]]),b_eq=np.r_[1,np.zeros(len(ids))],bounds=(0,None),method='highs')
        if r.status==2: return np.zeros(k),0.0
        if not r.success: raise RuntimeError(r.message)
        return r.x[:-1],r.x[-1]
    # All facets of conv(q)-R_+^k: enumerate positive support coordinate subsets.
    # On subset J, tied observations must have affine dimension |J|-1.
    faces=[]
    for m in range(1,k+1):
        for J in combinations(range(k),m):
            p=q[:,J]; rank=np.linalg.matrix_rank(p-p[0],tol=T)
            if rank<m-1: continue
            if m==1: normals=[np.ones(1)]
            elif rank==m-1:
                _,_,vh=np.linalg.svd(p-p[0]); normals=[vh[-1],-vh[-1]]
            else: normals=ConvexHull(p).equations[:,:-1]
            for a in normals:
                if min(a)<=T: continue
                w=np.zeros(k); w[list(J)]=a/a.sum(); h=max(q@w)
                if any(np.max(abs(w-f[0]))<T for f in faces): continue
                ids=np.flatnonzero(abs(q@w-h)<T)
                if np.linalg.matrix_rank(p[ids]-p[ids[0]],tol=T)!=m-1: continue
                # Independent LP: find maximum support value over convex combinations.
                r=linprog(-(q@w),A_eq=np.ones((1,n)),b_eq=[1],bounds=(0,None),method='highs')
                assert r.success and abs(-r.fun-h)<T
                faces.append((w,h,ids))
    def incidence(z): return [i+1 for i,(w,h,_) in enumerate(faces) if abs(z@w-h)<T]
    def label(ids): return '; '.join(names[i] for i in ids)
    def vertex(i):
        ids=[j for j in range(n) if j!=i]; r=linprog(np.zeros(len(ids)),A_eq=np.vstack([q[ids].T,np.ones(len(ids))]),b_eq=np.r_[q[i],1],bounds=(0,None),method='highs'); return not r.success
    obs=[]; efficient=[]
    for i,z in enumerate(q):
        g=dominance(z); w,t=support((i,)); strong=g<T
        assert strong==(t>T), (names[i],g,t)
        inc=incidence(z); assert strong==bool(inc and min(np.sum([faces[j-1][0] for j in inc],axis=0))>T)
        if strong: efficient.append(i)
        obs.append(dict(Capital=names[i],Pareto=strong,Vertice_observado=vertex(i),Ganho_dominancia=g,Peso_minimo=t,Facetas='; '.join(map(str,inc))))
    save('DMUs',obs)
    fr=[]
    for i,(w,h,ids) in enumerate(faces,1):
        a=w/span*S; rhs=h+(w/span)@lo
        fr.append(dict(Faceta=i,Tipo='Forte' if min(w)>T else 'Fraca',Dimensao=k-1,DMUs_incidentes=label(ids),Direcoes_livre_descarte='; '.join(c for c,v in zip(C,w) if v<T),**dict(zip(C,a)),RHS=rhs))
    save('Facetas',fr)
    # Independent LP for every subset of efficient observations; maximal strong faces.
    maximal=[]; subsets=[]
    for m in range(len(efficient),0,-1):
        for ids in combinations(efficient,m):
            w,t=support(ids); g=dominance(q[list(ids)].mean(0)); ok=t>T
            assert ok==(g<T),(ids,t,g)
            subsets.append(dict(DMUs=label(ids),Pareto_baricentro=ok,Ganho_dominancia=g,Peso_minimo=t))
            if ok and not any(set(ids)<=set(a[0]) for a in maximal): maximal.append((ids,w))
    save('Combinacoes',subsets)
    save('Faces_fortes_maximais',[dict(Face=i,Dimensao=np.linalg.matrix_rank(q[list(ids)]-q[ids[0]],tol=T),DMUs=label(ids),**dict(zip(C,w/span*S)),RHS=w@q[ids[0]]+(w/span)@lo) for i,(ids,w) in enumerate(maximal,1)])
    save('Intersecoes',[dict(Face_A=i+1,Face_B=j+1,DMUs=label(sorted(set(a[0])&set(b[0]))),Dimensao=np.linalg.matrix_rank(q[list(set(a[0])&set(b[0]))]-q[next(iter(set(a[0])&set(b[0])))],tol=T) if set(a[0])&set(b[0]) else -1) for (i,a),(j,b) in combinations(enumerate(maximal),2)])
    targets=[]
    for model,file in [('M0','Resultados_M0.xlsx'),('M1.1','Resultados_M1_1.xlsx')]:
        t=pd.read_excel(B/Path(file).stem/file,'Metas').pivot(index='Capital',columns='Indicador',values='Meta final').loc[names,C].to_numpy(float)
        for i,p in enumerate(t):
            z=(p*S-lo)/span; g=dominance(z); inc=incidence(z)
            violation=max(z@w-h for w,h,_ in faces)
            mi=[j+1 for j,(ids,w) in enumerate(maximal) if abs((z-q[ids[0]])@w)<T]
            targets.append(dict(Modelo=model,Capital=names[i],Pareto=bool(np.isfinite(g) and g<T),Ganho_dominancia=g,Violacao_max_facetas=violation,Facetas='; '.join(map(str,inc)),Faces_fortes_maximais='; '.join(map(str,mi)),Folga_Gasto=raw[i,0]-p[0],Folga_Docentes=raw[i,1]-p[1],Folga_Gasto_pct=100*(1-p[0]/raw[i,0]),Folga_Docentes_pct=100*(1-p[1]/raw[i,1])))
    save('Metas_e_folgas',targets)
    print('Facetas:',len(faces),'fortes:',sum(min(w)>T for w,_,_ in faces)); print('Pareto:',label(efficient)); print('Faces maximais:',[(label(ids),np.linalg.matrix_rank(q[list(ids)]-q[ids[0]],tol=T)) for ids,w in maximal]); print(pd.DataFrame(targets).groupby('Modelo').Pareto.agg(['sum','count'])); print('Maior violação:',max(r['Violacao_max_facetas'] for r in targets)); print(O)
if __name__=='__main__': main()
