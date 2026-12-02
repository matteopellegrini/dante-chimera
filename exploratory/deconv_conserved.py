import numpy as np, pandas as pd, sys
from scipy.optimize import nnls
M=pd.read_csv(sys.argv[1],sep='\t',index_col=0)
T=sys.argv[2]
meth=pd.read_csv(f'{T}/meth.tsv.gz',sep='\t',index_col=0); cov=pd.read_csv(f'{T}/cov.tsv.gz',sep='\t',index_col=0); meth=meth.where(cov>=10)
sheet=pd.read_csv(f'{T}/sample_sheet.tsv',sep='\t').set_index('sample')['cohort'].reindex(meth.columns)
wolves_old=[s for s in meth.columns if s.startswith('DogWolf') and s[-1] in 'MF']
new=[s for s in meth.columns if sheet[s]=='dante' and s!='DanteAge']
blood=wolves_old+new
emb=[s for s in meth.columns if sheet[s]=='embark']; dw=[s for s in meth.columns if sheet[s]=='dogwolf' and s not in wolves_old and not s.endswith('UG12')]
M=M[M.index.isin(meth.index)]
wb=meth.loc[M.index,blood].mean(axis=1)
hb=0.7*M['mye']+0.3*M['lym']
def run(sel,label):
    X=M.loc[sel,['epi','mye','lym']].values; out={}
    for s in meth.columns:
        y=meth.loc[sel,s].values; g=~np.isnan(y)
        if g.sum()<10: continue
        w,_=nnls(X[g],y[g]); out[s]=w/w.sum()
    E=pd.DataFrame(out,index=['epi','mye','lym']).T
    q=lambda ss: np.round(E.loc[[x for x in ss if x in E.index],'epi'].quantile([.05,.5,.95]).values,3)
    print(f"{label}: n={len(sel)} | blood wolves epi {q(blood)} | embark {q(emb)} | 2022 dogs {q(dw)} | Dante {E.loc['DanteAge'].round(3).to_dict()}",flush=True)
run(M.index,'all markers')
for tol in (0.15,0.1,0.05):
    run(M.index[(wb-hb).abs()<=tol],f'conserved |wolf-human blood|<={tol}')
