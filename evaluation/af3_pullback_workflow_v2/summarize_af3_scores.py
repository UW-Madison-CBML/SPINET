#!/usr/bin/env python3
"""Aggregate AF3 score folders into comparable, domain-level median/IQR tables.

Inputs are `sequence_summary.csv` produced by score_pullback_batch.py or
score_template_free_batch.py.  `domain_summary.csv` is optional for spot checking.

The input sequence scores already average AF3 diffusion samples within each
sequence/reference state and then average reference states within each sequence.
This script averages across candidate sequences within a domain, selects the
highest-mean-TM candidate for an oracle row, and summarizes across domains.

Example:
 python summarize_af3_scores.py \\
   --model dynamicmpnn_new=path/to/dynamicmpnn_new/scores \\
   --model pifold_new=path/to/pifold_new/scores \\
   --out summary_results

To restrict both models to exactly the same fully evaluated domains:
   --common-domains
"""
import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

METRICS = [('tm_score','TM-score'),('lddt','lDDT'),('rmsd','RMSD (A)'),('mean_plddt','pLDDT')]


def parse_spec(spec):
    if '=' not in spec:
        raise argparse.ArgumentTypeError('Expected LABEL=PATH, e.g. native=af3_batch_320_native_templatefree/scores')
    name, path = spec.split('=', 1)
    if not name.strip() or not path.strip():
        raise argparse.ArgumentTypeError('Both LABEL and PATH must be non-empty')
    return name.strip(), Path(path).expanduser()


def fmt(metric, series):
    s = pd.to_numeric(series,errors='coerce').dropna()
    if s.empty: return 'NA'
    q=s.quantile([.25,.5,.75])
    f = '{:.2f}' if metric=='mean_plddt' else '{:.3f}'
    return f.format(q.loc[.5])+' ('+f.format(q.loc[.25])+'–'+f.format(q.loc[.75])+')'


def collect(name, path, require_complete=True):
    file=path/'sequence_summary.csv' if path.is_dir() else path
    if not file.is_file(): raise FileNotFoundError(file)
    df=pd.read_csv(file)
    required={'domain','sequence_id','method','n_states','n_completed_states','af3_status'} | {m+'_state_mean' for m,_ in METRICS}
    if missing:=required-set(df.columns):
        raise ValueError(f'{file}: missing columns {sorted(missing)}')
    if (df['method'].nunique()!=1):
        raise ValueError(f'{file}: expected one method; saw {df.method.unique()}')
    if df.duplicated(['domain','sequence_id']).any():
        raise ValueError(f'{file}: duplicate domain/sequence_id')
    n_raw=len(df); n_dom=df.domain.nunique()
    ok=(df['af3_status']=='completed') & (df['n_completed_states']==df['n_states'])
    if require_complete:
        ok &= df['n_states'].eq(5)
    for m,_ in METRICS:
        df[m+'_state_mean']=pd.to_numeric(df[m+'_state_mean'],errors='coerce')
        ok &= df[m+'_state_mean'].notna()
    filtered=df.loc[ok].copy()
    # Fail closed on partially evaluated candidates: no quietly biased mean/best-of-five.
    expected=df.groupby('domain').size()
    observed=filtered.groupby('domain').size().reindex(expected.index,fill_value=0)
    valid_domains=expected.index[observed.eq(expected)]
    filtered=filtered[filtered.domain.isin(valid_domains)].copy()
    # A source with one sequence/domain has no real best-of-5.
    sz=filtered.groupby('domain').size()
    grouped=filtered.groupby('domain',sort=True)
    agg=grouped[[m+'_state_mean' for m,_ in METRICS]].mean().reset_index()
    agg['model']=name;agg['n_candidates']=agg.domain.map(sz)
    idx=filtered.groupby('domain')['tm_score_state_mean'].idxmax()
    selected=filtered.loc[idx].copy().reset_index(drop=True)
    selected['model']=name
    selected['n_candidates']=selected.domain.map(sz)
    diag={'model':name,'method_in_csv':df.method.iloc[0],'source':str(file),
          'raw_sequences':n_raw,'raw_domains':n_dom,'eligible_sequences':len(filtered),
          'eligible_domains':filtered.domain.nunique(),
          'excluded_domains':n_dom-filtered.domain.nunique(),
          'one_candidate_domains':int((sz==1).sum()),
          'five_candidate_domains':int((sz==5).sum()),
          'other_candidate_domains':int(((sz!=1)&(sz!=5)).sum()),
          'raw_n_states_counts':str(df.n_states.value_counts().sort_index().to_dict())}
    return agg,selected,diag


def table_row(name,kind,df,n_all):
    row={'Model':name,'Selection':kind,'N domains':len(df),'Comparison cohort N':n_all}
    for m,label in METRICS: row[label]=fmt(m,df[m+'_state_mean'] if kind!='Mean across candidates' else df[m+'_state_mean'])
    return row


def to_table(data,selected):
    rows=[]
    for name,df in data.items():
        rows.append(table_row(name,'Mean across candidates',df,len(df)))
        s=selected[name]
        n=s.n_candidates.value_counts().to_dict()
        if any(k>1 for k in n):
            rows.append(table_row(name,'Best available (TM oracle; mixed N)',s,len(df)))
        strict=s[s.n_candidates==5]
        if len(strict):
            rows.append(table_row(name,'Strict best-of-5 (TM oracle)',strict,len(df)))
    return pd.DataFrame(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument('--model',action='append',type=parse_spec,required=True,metavar='NAME=PATH',help='repeat for each model; PATH is scores/ or sequence_summary.csv')
    p.add_argument('--out',type=Path,required=True,help='output directory')
    p.add_argument('--common-domains',action='store_true',help='restrict every model to intersection of fully completed domain IDs')
    p.add_argument('--allow-incomplete-states',action='store_true',help='include 4-state sequences where complete; default requires exactly 5 states')
    args=p.parse_args()
    names=[x[0] for x in args.model]
    if len(set(names))!=len(names):p.error('Duplicate model labels')
    args.out.mkdir(parents=True,exist_ok=True)
    datasets={}; picks={};diags=[]
    for name,path in args.model:
        agg,selected,diag=collect(name,path,not args.allow_incomplete_states)
        datasets[name]=agg;picks[name]=selected;diags.append(diag)
    if args.common_domains:
        shared=set.intersection(*(set(df.domain) for df in datasets.values()))
        if not shared: raise SystemExit('No common domains!')
        datasets={name:df[df.domain.isin(shared)].copy() for name,df in datasets.items()}
        picks={name:df[df.domain.isin(shared)].copy() for name,df in picks.items()}
    # Unify column names for downstream reporting.
    def canonical(df):
        return df.rename(columns={m+'_state_mean':m for m,_ in METRICS})
    output=[]
    for name,domain_df in datasets.items():
        for kind, subset in [('Mean across candidates',domain_df)]:
            row={'Model':name,'Selection':kind,'N domains':len(subset)}
            for m,label in METRICS:row[label]=fmt(m,subset[m+'_state_mean'])
            output.append(row)
        choice=picks[name]
        if (choice.n_candidates>1).any():
            row={'Model':name,'Selection':'Best available (TM-selected; mixed candidates)','N domains':len(choice)}
            for m,label in METRICS:row[label]=fmt(m,choice[m+'_state_mean'])
            output.append(row)
        strict=choice[choice.n_candidates==5]
        if not strict.empty:
            row={'Model':name,'Selection':'Strict best-of-5 (TM-selected)','N domains':len(strict)}
            for m,label in METRICS:row[label]=fmt(m,strict[m+'_state_mean'])
            output.append(row)
    result=pd.DataFrame(output)
    result.to_csv(args.out/'summary_table.csv',index=False)
    pd.concat(datasets.values(),ignore_index=True).to_csv(args.out/'domain_mean_scores.csv',index=False)
    pd.concat(picks.values(),ignore_index=True).to_csv(args.out/'tm_selected_candidates.csv',index=False)
    pd.DataFrame(diags).to_csv(args.out/'diagnostics.csv',index=False)
    md=result.to_markdown(index=False)
    (args.out/'summary_table.md').write_text(md+'\n',encoding='utf-8')
    print(md)
    print('\nDiagnostics:')
    print(pd.DataFrame(diags)[['model','raw_domains','eligible_domains','excluded_domains','one_candidate_domains','five_candidate_domains']].to_string(index=False))
    if args.common_domains: print(f'Common domains: {len(next(iter(datasets.values())))}')
    print(f'\nSaved summary_table.csv, summary_table.md, domain_mean_scores.csv, tm_selected_candidates.csv, diagnostics.csv to {args.out}')

if __name__=='__main__': main()
