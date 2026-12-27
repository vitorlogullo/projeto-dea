"""M3_R: BCC/VRS orientado a outputs, duas fases lexicográficas.
Fase 1: max phi; X lambda <= x_o; Y lambda >= phi*y_o; sum(lambda)=1.
Fase 2: phi fixo; max sum(s_minus/x_o)+sum(s_plus/y_o),
X lambda + s_minus = x_o; Y lambda - s_plus = phi*y_o.
Todas as variáveis de folga e lambda >= 0; phi >= 0 (autoavaliação garante ótimo >= 1).
Eficiência radial = 1/phi; eficiência plena exige folgas nulas.
"""
from pathlib import Path
import numpy as np
import pandas as pd
import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt

BASE = Path(__file__).resolve().parents[2]
ARQUIVO = BASE / 'data' / 'Base de dados.xlsx'
PASTA = BASE / 'results' / 'Resultados_M3_R'
TOL = 1e-6
NOMES = ['Capital','Matriculas','Docentes','Alunos_100','Gasto','Docentes_100',
         'Aprovacao','Abandono','Nao_abandono','Portugues','Matematica','INSE']
CAB = ['Capitais','Numero de Alunos (Anos Iniciais)','Quantidade total de Docentes  (Anos Iniciais)',
       'Alunos / 100 (Anos Iniciais)','Gasto por Aluno','Professores/100Alunos (Anos Iniciais)',
       'Taxa de Aprovação (Anos Iniciais)','Taxa de Abandono (Anos Iniciais)',
       'Taxa de não Abandono (Anos Iniciais)','Saeb Português      5º ano','Saeb Matemática 5º ano','Média nivel INSE']
IX = ['Gasto','Docentes_100']; OY = ['Portugues','Matematica']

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
    # Escalas positivas por coluna: melhor condicionamento, sem mudar o DEA.
    sx=X.mean(axis=0); sy=Y.mean(axis=0); x=X/sx; y=Y/sy
    n,m=x.shape; s=y.shape[1]
    with gp.Model('M3_R') as mod:
        mod.Params.OutputFlag=0; mod.Params.FeasibilityTol=1e-9; mod.Params.OptimalityTol=1e-9
        lam=mod.addVars(n,lb=0,name='lambda'); phi=mod.addVar(lb=0,name='phi')
        sm=mod.addVars(m,lb=0,name='s_menos'); sp=mod.addVars(s,lb=0,name='s_mais')
        mod.addConstr(gp.quicksum(lam[j] for j in range(n))==1,name='VRS')
        for i in range(m): mod.addConstr(gp.quicksum(x[j,i]*lam[j] for j in range(n))+sm[i]==x[o,i],name=f'input_{i}')
        for r in range(s): mod.addConstr(gp.quicksum(y[j,r]*lam[j] for j in range(n))-sp[r]==phi*y[o,r],name=f'output_{r}')
        mod.setObjective(phi,GRB.MAXIMIZE); mod.optimize()
        if mod.Status!=GRB.OPTIMAL: raise RuntimeError(f'Fase 1 DMU {o}: status {mod.Status}')
        p=phi.X; l1=np.array([lam[j].X for j in range(n)])
        # Multiplicadores da fase 1, convertidos para unidades originais.
        u=np.array([-mod.getConstrByName(f'output_{r}').Pi/sy[r] for r in range(s)])
        v=np.array([mod.getConstrByName(f'input_{i}').Pi/sx[i] for i in range(m)])
        intercepto=mod.getConstrByName('VRS').Pi
        phi.LB=p; phi.UB=p
        mod.setObjective(gp.quicksum(sm[i]/x[o,i] for i in range(m))+gp.quicksum(sp[r]/y[o,r] for r in range(s)),GRB.MAXIMIZE)
        mod.optimize()
        if mod.Status!=GRB.OPTIMAL: raise RuntimeError(f'Fase 2 DMU {o}: status {mod.Status}')
        l2=np.array([lam[j].X for j in range(n)]); a=np.array([sm[i].X*sx[i] for i in range(m)]); b=np.array([sp[r].X*sy[r] for r in range(s)])
        z=mod.ObjVal
        if abs(l1.sum()-1)>TOL or abs(l2.sum()-1)>TOL or p<1-TOL: raise RuntimeError('Convexidade ou fator radial inconsistente')
        if not np.allclose(l2@X,X[o]-a,rtol=1e-7,atol=1e-7) or not np.allclose(l2@Y,p*Y[o]+b,rtol=1e-7,atol=1e-7): raise RuntimeError('Projeção inconsistente')
        classe='Plenamente eficiente' if abs(p-1)<=TOL and z<=TOL else ('Radialmente eficiente com folgas' if abs(p-1)<=TOL else 'Ineficiente')
        return p,z,l1,l2,a,b,u,v,intercepto,classe

def main():
    d=ler(); X=d[IX].to_numpy(float); Y=d[OY].to_numpy(float); nomes=d.Capital.tolist(); PASTA.mkdir(exist_ok=True)
    res=[]; L1=[]; L2=[]; folgas=[]; metas=[]; pesos=[]; refs=[]; fatores=[]
    for o,nome in enumerate(nomes):
        p,z,l1,l2,a,b,u,v,w,classe=resolver(X,Y,o); L1.append(l1); L2.append(l2)
        res.append([nome,'Ótimo','Ótimo',p,1/p,100/p,100*(1-1/p),100*(p-1),z,classe,d.INSE.iloc[o]])
        folgas.append([nome,*a,*b]); pesos.append([nome,*v,*u,w])
        for k,var in enumerate(IX): metas.append([nome,var,X[o,k],X[o,k],a[k],X[o,k]-a[k]])
        for k,var in enumerate(OY):
            metas.append([nome,var,Y[o,k],p*Y[o,k],b[k],p*Y[o,k]+b[k]])
            fatores.append([nome,var,p,100*(p-1),100*b[k]/Y[o,k],100*(p-1+b[k]/Y[o,k])])
        print(f'\n{nome} | phi={p:.9f} | eficiência={100/p:.6f}% | Z2={z:.9f} | {classe}')
        for j,ref in enumerate(nomes):
            print(f'  {ref:25s} lambda1={l1[j]:.9f} lambda2={l2[j]:.9f}')
            if l2[j]>TOL: refs.append([nome,ref,l2[j]])
    R=pd.DataFrame(res,columns=['Capital','Status F1','Status F2','Phi ótimo','Eficiência','Eficiência %','Ineficiência %','Expansão radial %','Objetivo F2','Classificação','INSE'])
    B=pd.DataFrame(refs,columns=['Avaliada','Referência','Lambda F2'])
    M=pd.DataFrame(metas,columns=['Capital','Indicador','Observado','Meta radial','Folga','Meta final'])
    F=pd.DataFrame(folgas,columns=['Capital',*IX,*OY]); W=pd.DataFrame(pesos,columns=['Capital',*['v_'+i for i in IX],*['u_'+r for r in OY],'Intercepto VRS'])
    freq=B[B.Avaliada!=B.Referência].groupby('Referência').size().reindex(nomes,fill_value=0).rename('Frequência sem autorreferência')
    P=pd.DataFrame(fatores,columns=['Capital','Output','Phi radial','Expansão radial %','Folga output %','Expansão final %'])
    corr=R[['INSE','Eficiência %','Ineficiência %']].corr()
    with pd.ExcelWriter(PASTA/'Resultados_M3_R.xlsx',engine='openpyxl') as out:
        for nome,t in [('Dados',d),('Eficiência',R),('Fatores de expansão',P),('Correlação INSE',corr),('Lambdas F1',pd.DataFrame(L1,index=nomes,columns=nomes)),('Lambdas F2',pd.DataFrame(L2,index=nomes,columns=nomes)),('Benchmarks',B),('Folgas',F),('Metas',M),('Multiplicadores F1',W),('Frequência',freq.to_frame()),('Resumo',R.groupby('Classificação').size().rename('Quantidade').to_frame())]:
            t.to_excel(out,sheet_name=nome,index=nome in ['Lambdas F1','Lambdas F2','Frequência','Resumo','Correlação INSE'])
            ws=out.sheets[nome]; ws.freeze_panes='B2'; ws.auto_filter.ref=ws.dimensions
            for col in ws.columns:
                ws.column_dimensions[col[0].column_letter].width=min(42,max(15,max(len(str(c.value or '')) for c in col)+2))
    from matplotlib.patches import Patch
    cores={'Plenamente eficiente':'forestgreen','Radialmente eficiente com folgas':'darkorange','Ineficiente':'steelblue'}
    for coluna,arquivo in [('Eficiência %','Eficiencia'),('Ineficiência %','Ineficiencia')]:
        r=R.sort_values(coluna); fig,ax=plt.subplots(figsize=(12,10))
        barras=ax.barh(r.Capital,r[coluna].clip(lower=0),color=r['Classificação'].map(cores))
        if arquivo=='Eficiencia':
            minimo=min(95,5*np.floor(r[coluna].min()/5)); ax.set_xlim(minimo,102); ax.axvline(100,color='black',ls='--',lw=1)
        else: ax.set_xlim(0,max(.1,r[coluna].max()*1.18))
        ax.bar_label(barras,labels=[f'{v:.2f}%' for v in r[coluna]],padding=4,fontsize=8)
        ax.set(xlabel=coluna,title=f'M3-R — {arquivo} radial'); ax.grid(axis='x',alpha=.25); ax.set_axisbelow(True)
        ax.legend(handles=[Patch(color=c,label=k) for k,c in cores.items()],loc='upper center',bbox_to_anchor=(.5,-.06),fontsize=8)
        fig.tight_layout(); fig.savefig(PASTA/f'{arquivo}.png',dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(9,6)); ax.scatter(R.INSE,R['Ineficiência %'])
    if R.INSE.nunique()>1 and R['Ineficiência %'].std()>1e-10:
        a,b=np.polyfit(R.INSE,R['Ineficiência %'],1); xx=np.linspace(R.INSE.min(),R.INSE.max(),100); ax.plot(xx,a*xx+b,ls='--',label=f'Pearson r={corr.loc["INSE","Ineficiência %"]:.4f}'); ax.legend()
    ax.set(xlabel='INSE médio',ylabel='Ineficiência radial (%)',title='M3-R — INSE e ineficiência'); fig.tight_layout(); fig.savefig(PASTA/'INSE_Ineficiencia.png',dpi=300); plt.close(fig)
    fig,ax=plt.subplots(figsize=(12,10)); P.pivot(index='Capital',columns='Output',values='Expansão final %').reindex(nomes)[OY].plot.barh(ax=ax); ax.set(xlabel='Expansão individual (%)',title='M3-R — Expansão final (radial + folgas)'); fig.tight_layout(); fig.savefig(PASTA/'Expansoes.png',dpi=300); plt.close(fig)
    # Folgas de output em porcentagem do valor observado, separadas da expansão radial.
    fig,ax=plt.subplots(figsize=(12,10))
    P.pivot(index='Capital',columns='Output',values='Folga output %').reindex(nomes)[OY].plot.barh(ax=ax)
    ax.set(xlabel='Folga adicional (% do observado)',title='M3-R — Folgas de aprendizagem')
    fig.tight_layout(); fig.savefig(PASTA/'Folgas_outputs.png',dpi=300); plt.close(fig)
    # Comparação opcional com resultados já calculados do M3 (não reexecuta o modelo).
    candidatos=[BASE/'results'/'Resultados_M3'/'Resultados_M3.xlsx',BASE/'results'/'Resultados_M3.xlsx']
    anterior=next((c for c in candidatos if c.is_file()),None)
    if anterior is not None:
        nr=pd.read_excel(anterior,sheet_name='Eficiência')
        C=R[['Capital','Eficiência %','Classificação']].merge(nr[['Capital','Eficiência %','Classificação']],on='Capital',suffixes=(' radial',' não radial'),validate='one_to_one')
        if len(C)!=len(R): raise ValueError('Capitais do M3 e M3-R não coincidem.')
        C['Diferença radial - não radial (p.p.)']=C['Eficiência % radial']-C['Eficiência % não radial']
        C['Validação E_NR <= E_R']=C['Diferença radial - não radial (p.p.)']>=-100*TOL
        with pd.ExcelWriter(PASTA/'Resultados_M3_R.xlsx',engine='openpyxl',mode='a') as out:
            C.to_excel(out,sheet_name='Comparação M3',index=False)
        fig,ax=plt.subplots(figsize=(12,10))
        C.sort_values('Eficiência % radial').set_index('Capital')[['Eficiência % radial','Eficiência % não radial']].plot.barh(ax=ax)
        ax.set(xlabel='Eficiência (%)',title='M3-R × M3 — Comparação de escores')
        ax.set_xlim(min(95,5*np.floor(C[['Eficiência % radial','Eficiência % não radial']].min().min()/5)),102)
        fig.tight_layout(); fig.savefig(PASTA/'Comparacao_M3.png',dpi=300); plt.close(fig)
        if not C['Validação E_NR <= E_R'].all(): print('ATENÇÃO: verificar divergência de escores ou bases entre M3 e M3-R.')
    # Projeções reais do modelo completo, sem inventar uma fronteira 2D.
    for i in IX:
        for r in OY:
            fig,ax=plt.subplots(figsize=(9,6)); ax.scatter(d[i],d[r],label='Observado');
            for o,nome in enumerate(nomes):
                tx=np.asarray(L2[o])@X; ty=np.asarray(L2[o])@Y
                a=IX.index(i); b=OY.index(r); ax.annotate('',xy=(tx[a],ty[b]),xytext=(X[o,a],Y[o,b]),arrowprops={'arrowstyle':'->','alpha':.45}); ax.annotate(nome[1:3],(X[o,a],Y[o,b]),fontsize=7)
            ax.scatter(np.asarray(L2)@X[:,IX.index(i)],np.asarray(L2)@Y[:,OY.index(r)],marker='x',label='Meta final'); ax.set(xlabel=i,ylabel=r,title='Projeções do M3_R em dois eixos (não é fronteira 2D)'); ax.legend(); fig.tight_layout(); fig.savefig(PASTA/f'Projecao_{i}_{r}.png',dpi=180); plt.close(fig)
    print('\n',R.to_string(index=False)); print(f'\nResultados: {PASTA}')

if __name__=='__main__': main()
