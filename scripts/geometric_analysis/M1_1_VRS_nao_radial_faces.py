"""M1.1 — DEA VRS não radial orientado a outputs (tipo Russell).
Para cada DMU o: max Z1 = sum_r(phi_r)/s.
X lambda + s_minus = x_o; Y lambda = phi_r*y_ro (por output).
Sum_j lambda_j = 1; lambda >= 0; s_minus >= 0; phi_r >= 1.
Fase 2: fixar a média ótima Z1 e maximizar Z2=sum_i(s_minus_i/x_io).
E=1/Z1; I=100*(1-E). Metas X lambda e Y lambda da fase 2.
As folgas dos inputs não integram o escore. Os fatores individuais podem
mudar entre fases; ambas as soluções são exportadas. Lambdas não necessariamente únicos.
Escalas positivas por coluna não alteram a formulação. INSE é contextual.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2]
ARQUIVO = BASE / 'data' / 'Base de dados.xlsx'
PASTA = BASE / 'results' / 'Resultados_M1_1'
TOL = 1e-6
NOMES = ['Capital','Matriculas','Docentes','Alunos_100','Gasto','Docentes_100',
         'Aprovacao','Abandono','Nao_abandono','Portugues','Matematica','INSE']
CAB = ['Capitais','Numero de Alunos (Anos Iniciais)','Quantidade total de Docentes  (Anos Iniciais)',
       'Alunos / 100 (Anos Iniciais)','Gasto por Aluno','Professores/100Alunos (Anos Iniciais)',
       'Taxa de Aprovação (Anos Iniciais)','Taxa de Abandono (Anos Iniciais)',
       'Taxa de não Abandono (Anos Iniciais)','Saeb Português      5º ano','Saeb Matemática 5º ano','Média nivel INSE']
IX = ['Gasto','Docentes_100']; OY = ['Aprovacao','Nao_abandono','Portugues','Matematica']

def ler():
    d = pd.read_excel(ARQUIVO, sheet_name='Anos Iniciais', usecols='A:L').dropna(how='all')
    if [' '.join(str(c).split()) for c in d.columns] != [' '.join(c.split()) for c in CAB]:
        raise ValueError('Cabeçalhos ou ordem das colunas diferentes da base original.')
    d.columns = NOMES
    d['Capital'] = d['Capital'].astype('string').str.strip()
    d[NOMES[1:]] = d[NOMES[1:]].apply(pd.to_numeric, errors='raise')
    if len(d)!=26 or d.isna().any().any() or d.Capital.duplicated().any() or not np.isfinite(d[NOMES[1:]].to_numpy()).all():
        raise ValueError('Esperadas 26 capitais únicas, sem dados ausentes ou infinitos.')
    if (d[IX+OY+['Matriculas','Docentes']]<=0).any().any(): raise ValueError('Valores não positivos.')
    if not d[['Aprovacao','Abandono','Nao_abandono']].apply(lambda c:c.between(0,100)).all().all(): raise ValueError('Taxas fora de 0–100.')
    if not np.allclose(d.Nao_abandono,100-d.Abandono,atol=0.05,rtol=0): raise ValueError('Não abandono inconsistente.')
    if (d.Aprovacao+d.Abandono>100.05).any(): raise ValueError('Aprovação + abandono > 100.')
    if not np.allclose(d.Docentes_100,100*d.Docentes/d.Matriculas,atol=0.005,rtol=0): raise ValueError('Razão docentes/alunos inconsistente.')
    return d


def resolver(X,Y,o):
    sx=X.mean(axis=0); sy=Y.mean(axis=0); x=X/sx; y=Y/sy
    n,m=x.shape; s=y.shape[1]
    with gp.Model('M1_1') as mod:
        mod.Params.OutputFlag=0
        mod.Params.FeasibilityTol=1e-9; mod.Params.OptimalityTol=1e-9
        lam=mod.addVars(n,lb=0,name='lambda')
        phi=mod.addVars(s,lb=1,name='phi')
        sm=mod.addVars(m,lb=0,name='s_menos')
        mod.addConstr(lam.sum()==1,name='VRS')
        for i in range(m):
            mod.addConstr(gp.quicksum(x[j,i]*lam[j] for j in range(n))+sm[i]==x[o,i],name=f'input_{i}')
        for r in range(s):
            mod.addConstr(gp.quicksum(y[j,r]*lam[j] for j in range(n))==phi[r]*y[o,r],name=f'output_{r}')
        media=phi.sum()/s
        mod.setObjective(media,GRB.MAXIMIZE); mod.optimize()
        if mod.Status!=GRB.OPTIMAL: raise RuntimeError(f'Fase 1 DMU {o}: status {mod.Status}')
        z1=mod.ObjVal; l1=np.array([lam[j].X for j in range(n)])
        p1=np.array([phi[r].X for r in range(s)])
        # Duais das igualdades em unidades originais (sinais conforme a restrição).
        dual=np.array([mod.getConstrByName(f'input_{i}').Pi/sx[i] for i in range(m)]+[mod.getConstrByName(f'output_{r}').Pi/sy[r] for r in range(s)]+[mod.getConstrByName('VRS').Pi])
        mod.addConstr(media==z1,name='fixar_media')
        mod.setObjective(gp.quicksum(sm[i]/x[o,i] for i in range(m)),GRB.MAXIMIZE); mod.optimize()
        if mod.Status!=GRB.OPTIMAL: raise RuntimeError(f'Fase 2 DMU {o}: status {mod.Status}')
        z2=mod.ObjVal; l2=np.array([lam[j].X for j in range(n)])
        p2=np.array([phi[r].X for r in range(s)]); a=np.array([sm[i].X*sx[i] for i in range(m)])
        for l,p in [(l1,p1),(l2,p2)]:
            if abs(l.sum()-1)>TOL or l.min() < -TOL or p.min()<1-TOL or abs(p.mean()-z1)>TOL or not np.allclose(l@Y,p*Y[o],rtol=1e-7,atol=1e-7) or np.any(l@X>X[o]+TOL*X[o]): raise RuntimeError('Solução inconsistente')
        if not np.allclose(l2@X,X[o]-a,rtol=1e-7,atol=1e-7): raise RuntimeError('Folgas inconsistentes')
        classe='Plenamente eficiente' if abs(z1-1)<=TOL and z2<=TOL else ('Não radialmente eficiente com folgas' if abs(z1-1)<=TOL else 'Ineficiente')
        return z1,z2,l1,l2,p1,p2,a,dual,classe

def main():
    d=ler(); X=d[IX].to_numpy(float); Y=d[OY].to_numpy(float); nomes=d.Capital.tolist(); PASTA.mkdir(exist_ok=True)
    res=[]; L1=[]; L2=[]; fatores=[]; folgas=[]; metas=[]; pesos=[]; refs=[]
    for o,nome in enumerate(nomes):
        z1,z2,l1,l2,p1,p2,a,dual,classe=resolver(X,Y,o)
        L1.append(l1); L2.append(l2)
        res.append([nome,'Ótimo','Ótimo',z1,1/z1,100/z1,100*(1-1/z1),100*(z1-1),z2,classe,d.INSE.iloc[o]])
        folgas.append([nome,*a,*(100*a/X[o]),*(X[o]-a)]); pesos.append([nome,*dual])
        for k,var in enumerate(IX): metas.append([nome,var,X[o,k],(l1@X)[k],a[k],(l2@X)[k]])
        for k,var in enumerate(OY):
            metas.append([nome,var,Y[o,k],p1[k]*Y[o,k],0,p2[k]*Y[o,k]])
            fatores.append([nome,var,p1[k],p2[k],100*(p1[k]-1),100*(p2[k]-1)])
        print(f'\n{nome} | Z1={z1:.9f} | E={100/z1:.6f}% | Z2={z2:.9f} | {classe}')
        print('Fatores F1:',p1,'Fatores F2:',p2)
        for j,ref in enumerate(nomes):
            print(f'  {ref:25s} lambda1={l1[j]:.9f} lambda2={l2[j]:.9f}')
            if l2[j]>TOL: refs.append([nome,ref,l2[j]])
    R=pd.DataFrame(res,columns=['Capital','Status F1','Status F2','Objetivo F1','Eficiência','Eficiência %','Ineficiência %','Expansão média %','Objetivo F2','Classificação','INSE'])
    B=pd.DataFrame(refs,columns=['Avaliada','Referência','Lambda F2'])
    M=pd.DataFrame(metas,columns=['Capital','Indicador','Observado','Meta F1','Folga input F2','Meta final'])
    F=pd.DataFrame(folgas,columns=['Capital',*['Folga '+i for i in IX],*['Folga % '+i for i in IX],*['Meta '+i for i in IX]]); W=pd.DataFrame(pesos,columns=['Capital',*['dual_'+i for i in IX+OY],'Intercepto VRS'])
    P=pd.DataFrame(fatores,columns=['Capital','Output','Phi F1','Phi F2','Expansão F1 %','Expansão F2 %'])
    freq=B[B.Avaliada!=B.Referência].groupby('Referência').size().reindex(nomes,fill_value=0).rename('Frequência sem autorreferência')
    corr=R[['INSE','Eficiência %','Ineficiência %']].corr()
    with pd.ExcelWriter(PASTA/'Resultados_M1_1.xlsx',engine='openpyxl') as out:
        for nome,t in [('Dados',d),('Eficiência',R),('Lambdas F1',pd.DataFrame(L1,index=nomes,columns=nomes)),('Lambdas F2',pd.DataFrame(L2,index=nomes,columns=nomes)),('Benchmarks',B),('Folgas',F),('Metas',M),('Fatores de expansão',P),('Duais F1',W),('Frequência',freq.to_frame()),('Resumo',R.groupby('Classificação').size().rename('Quantidade').to_frame()),('Correlação INSE',corr)]:
            t.to_excel(out,sheet_name=nome,index=nome in ['Lambdas F1','Lambdas F2','Frequência','Resumo','Correlação INSE'])
            ws=out.sheets[nome]; ws.freeze_panes='B2'; ws.auto_filter.ref=ws.dimensions
            for col in ws.columns: ws.column_dimensions[col[0].column_letter].width=min(42,max(15,max(len(str(c.value or '')) for c in col)+2))
    from matplotlib.patches import Patch
    cores={'Plenamente eficiente':'forestgreen','Não radialmente eficiente com folgas':'darkorange','Ineficiente':'steelblue'}
    for coluna,arquivo in [('Eficiência %','Eficiencia'),('Ineficiência %','Ineficiencia')]:
        r=R.sort_values(coluna); fig,ax=plt.subplots(figsize=(12,10))
        barras=ax.barh(r.Capital,r[coluna].clip(lower=0),color=r['Classificação'].map(cores))
        if arquivo=='Eficiencia':
            minimo=min(95,5*np.floor(r[coluna].min()/5)); ax.set_xlim(minimo,102); ax.axvline(100,color='black',ls='--',lw=1)
        else: ax.set_xlim(0,max(.1,r[coluna].max()*1.18))
        ax.bar_label(barras,labels=[f'{v:.2f}%' for v in r[coluna]],padding=4,fontsize=8)
        ax.set(xlabel=coluna,title=f'M1.1 — {arquivo} não radial'); ax.grid(axis='x',alpha=.25); ax.set_axisbelow(True)
        ax.legend(handles=[Patch(color=c,label=k) for k,c in cores.items()],loc='upper center',bbox_to_anchor=(.5,-.06),fontsize=8)
        fig.tight_layout(); fig.savefig(PASTA/f'{arquivo}.png',dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6)); ax.scatter(R.INSE,R['Ineficiência %'])
    if R.INSE.nunique()>1 and R['Ineficiência %'].std()>1e-10:
        a,b=np.polyfit(R.INSE,R['Ineficiência %'],1); xx=np.linspace(R.INSE.min(),R.INSE.max(),100); ax.plot(xx,a*xx+b,ls='--',label=f'Pearson r={corr.loc["INSE","Ineficiência %"]:.4f}'); ax.legend()
    ax.set(xlabel='INSE médio',ylabel='Ineficiência não radial (%)',title='M1.1 — INSE e ineficiência'); fig.tight_layout(); fig.savefig(PASTA/'INSE_Ineficiencia.png',dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,10)); P.pivot(index='Capital',columns='Output',values='Expansão F2 %').reindex(nomes)[OY].plot.barh(ax=ax); ax.set(xlabel='Expansão individual (%)',title='M1.1 — Fatores de expansão finais'); fig.tight_layout(); fig.savefig(PASTA/'Expansoes.png',dpi=300); plt.close(fig)
    faces, vertices = graficos_faces(d, X, Y, nomes)
    with pd.ExcelWriter(PASTA/'Faces_3D.xlsx',engine='openpyxl') as out:
        faces.to_excel(out,sheet_name='Faces',index=False)
        vertices.to_excel(out,sheet_name='Vertices',index=False)
    print('\nFaces 3D:',faces.groupby(['Output','Tipo']).size().to_string())
    print('\n',R.to_string(index=False)); print(f'\nResultados: {PASTA}')

def graficos_faces(d, X, Y, nomes):
    """Faces superiores do hull VRS reduzido. Não são faces do PPS 6D.
    Normais externas em coordenadas normalizadas: (-,-,+) forte;
    (0,-,+), (-,0,+), (0,0,+) fraca. Arestas internas de triangulação omitidas.
    Raios de livre descarte e faces verticais não são desenhados.
    """
    from scipy.spatial import ConvexHull
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from collections import Counter
    pasta=PASTA/'Graficos_3D'; pasta.mkdir(parents=True,exist_ok=True)
    registros=[]; vertices=[]
    rotulos=['Aprovação (%)','Não abandono (%)','Saeb — Português','Saeb — Matemática']
    for r,output in enumerate(OY):
        P=np.column_stack([X,Y[:,r]]); origem=P.min(axis=0); escala=np.ptp(P,axis=0)
        if np.any(escala<=0): raise ValueError(f'Variável constante: {output}')
        Q=(P-origem)/escala
        if np.linalg.matrix_rank(Q-Q[0])!=3: raise ValueError(f'Hull sem dimensão 3: {output}')
        hull=ConvexHull(Q); grupos=[]; eps=1e-8
        for simplex,eq in zip(hull.simplices,hull.equations):
            a,b,c,k=eq
            if c<=eps or a>eps or b>eps: continue
            tipo='Forte' if a < -eps and b < -eps else 'Fraca'
            grupo=next((g for g in grupos if np.allclose(g['eq'],eq,atol=eps,rtol=0)),None)
            if grupo is None:
                grupo={'eq':eq,'tipo':tipo,'tri':[]}; grupos.append(grupo)
            grupo['tri'].append(simplex)
        fig=plt.figure(figsize=(11,8)); ax=fig.add_subplot(111,projection='3d')
        # Exibir gasto em milhares de reais, sem alterar os dados do modelo.
        V=P.copy(); V[:,0]/=1000
        fortes=set(); fracas=set()
        for f,g in enumerate(grupos,1):
            ids=sorted(set(int(i) for tri in g['tri'] for i in tri))
            eq=g['eq']; tipo=g['tipo']; cor='#16776b' if tipo=='Forte' else '#b87922'
            (fortes if tipo=='Forte' else fracas).update(ids)
            ax.add_collection3d(Poly3DCollection([V[t] for t in g['tri']],facecolors=cor,edgecolors='none',alpha=.18))
            edges=Counter(tuple(sorted((int(t[i]),int(t[(i+1)%3])))) for t in g['tri'] for i in range(3))
            for (i,j),count in edges.items():
                if count==1: ax.plot(*V[[i,j]].T,color=cor,linestyle='--',linewidth=2)
            a,b,c,k=eq; normal=eq[:3]/escala; intercepto=k-normal@origem
            if np.max(P@normal+intercepto)>1e-7: raise RuntimeError('Plano não suporta o hull')
            registros.append([output,f,tipo,len(ids),*normal,intercepto,'; '.join(nomes[i] for i in ids)])
            for i in ids: vertices.append([output,f,tipo,nomes[i],*P[i]])
        # Identificar também vértices Pareto isolados / arestas sem face forte 2D,
        # por LP de dominância no PPS reduzido (não altera o M1).
        from scipy.optimize import linprog
        pareto=[]
        for i,q in enumerate(Q):
            A=np.vstack([Q[:,:2].T,-Q[:,2]])
            sol=linprog(Q[:,0]+Q[:,1]-Q[:,2],A_ub=A,b_ub=np.r_[q[:2],-q[2]],A_eq=np.ones((1,len(Q))),b_eq=[1],bounds=(0,None),method='highs')
            if not sol.success: raise RuntimeError(sol.message)
            if q[0]+q[1]-q[2]-sol.fun<=1e-7: pareto.append(i)
        outros=[i for i in range(len(P)) if i not in pareto]
        ax.scatter(*V[outros].T,color='#777777',s=24,alpha=.7,depthshade=False)
        ax.scatter(*V[pareto].T,color='#16776b',s=48,depthshade=False)
        for i in pareto: ax.text(*V[i],nomes[i].split(':')[0].strip('() '),fontsize=8)
        ax.set(xlabel='Gasto por aluno (R$ mil)',ylabel='Docentes por 100 alunos',zlabel=rotulos[r],title=f'M1.1 — PPS reduzido: {rotulos[r]}')
        ax.view_init(elev=25,azim=-125); ax.set_box_aspect((1.2,1,0.85))
        ax.legend(handles=[Line2D([0],[0],color='#16776b',ls='--',label='Face forte (contorno)'),Line2D([0],[0],color='#b87922',ls='--',label='Face fraca (contorno)'),Line2D([0],[0],marker='o',color='none',markerfacecolor='#16776b',markeredgecolor='#16776b',label='DMU Pareto eficiente no PPS reduzido'),Line2D([0],[0],marker='o',color='none',markerfacecolor='#777777',markeredgecolor='#777777',label='Demais DMUs')],loc='upper left',fontsize=8)
        fig.text(.5,.025,'Faces superiores do envoltório convexo observado; extensões de livre descarte não exibidas.',ha='center',fontsize=9)
        fig.subplots_adjust(left=.02,right=.94,bottom=.08,top=.92)
        fig.savefig(pasta/f'Fronteira_{output}.png',dpi=300); plt.close(fig)
    return (pd.DataFrame(registros,columns=['Output','Face','Tipo','N vertices','Coef Gasto','Coef Docentes','Coef Output','Intercepto','Capitais vertices']),pd.DataFrame(vertices,columns=['Output','Face','Tipo','Capital','Gasto','Docentes_100','Valor output']))

if __name__=='__main__': main()
