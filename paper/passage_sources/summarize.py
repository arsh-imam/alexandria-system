#!/usr/bin/env python3
"""Print the deployment follow-up's recorded collection counts (Table S29c). Python 3.8+."""
import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
SNAPSHOT = '07e305ce0e7fee8c8d8fbda5ced68cd67ba66b2d1a6e7f462a8097a95ecea04f'
COLLECTIONS = ('wikipedia','wikiquote','wikivoyage','wikibooks','wikinews','wiktionary','ifixit')
BENCH = ('PopQA','EntityQuestions')
ARMS = ('full','native_only')
CATS = ('hybrid_only','native_only','both_positive','both_negative')
PAIR = {(1,0):CATS[0],(0,1):CATS[1],(1,1):CATS[2],(0,0):CATS[3]}
def check(ok, message):
    if not ok: raise ValueError(message)
def marginal(rows, fields):
    result = Counter()
    for row in rows:
        check(type(row['count']) is int and row['count']>0,'invalid count')
        result[tuple(row[k] for k in fields)] += row['count']
    return result
def validate_matrix(path, availability, methods, native):
    with path.open(encoding='utf-8') as f: rows=[json.loads(x) for x in f if x.strip()]
    by={(r['qid'],r['replicate'],r['arm']):r for r in rows}
    ids={q for q,_,_ in by}; reps=('R1','R2','R3')
    check(len(rows)==len(by)==2400 and len(ids)==400 and set(by)==set(itertools.product(ids,reps,ARMS)),'matrix pairing')
    av,mt,nt=Counter(),Counter(),Counter()
    for q,r in itertools.product(ids,reps):
        a,b=[by[q,r,arm] for arm in ARMS]
        category=PAIR[a['values']['containment'],b['values']['containment']]
        check(a['source']==b['source'],'matrix benchmark mismatch')
        for arm,row in zip(ARMS,(a,b)):
            key=(row['source'],category,arm); orig=row['selected_origins']
            av[key+('observed' if isinstance(orig,list) else 'missing',)]+=1
            for o in orig or []:
                if o.startswith('deep:'):
                    mt[key+('native',)]+=1
                    nt[key+('wikipedia' if o=='deep:wikipedia' else 'other_native',)]+=1
                else: mt[key+({'vector':'aux_vector','bm25':'aux_bm25','title':'aux_title'}[o],)]+=1
    check((av,mt,nt)==(availability,methods,native),'matrix marginals disagree')
    print('Matrix reconciliation passed (availability, retrieval-method and native-collection counts).')
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--matrix',type=Path,help='optional ext08/matrix.jsonl from the separate numerical review kit')
    args=p.parse_args()
    raw=(ROOT/'selected_sources.json').read_bytes()
    check(hashlib.sha256(raw).hexdigest()==SNAPSHOT,'aggregate file digest mismatch')
    data=json.loads(raw); slots=data['slots']; fields=('benchmark','containment_category','arm')
    available=marginal(data['availability'],fields+('selected_list_status',))
    methods=marginal(slots,fields+('retrieval_method',))
    native=marginal([r for r in slots if r['retrieval_method']=='native'],fields+('collection',))
    check(sum(available.values())==2400 and len(available)==16 and all(k[-1]=='observed' for k in available),'selection availability')
    if args.matrix:validate_matrix(args.matrix,available,methods,native)
    aux=[r for r in slots if r['retrieval_method'].startswith('aux_')]
    check(all(r['arm']=='full' and r['collection'] in COLLECTIONS for r in aux),'unmapped auxiliary collection')
    def total(rs,**filters):
        return sum(r['count'] for r in rs if all(r[k]==v for k,v in filters.items()))
    columns=[{}, {'benchmark':BENCH[0]}, {'benchmark':BENCH[1]}, {'containment_category':CATS[0]}, {'containment_category':CATS[1]}]
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['Hybrid auxiliary collection','All','PopQA','EntityQuestions','Only hybrid matched','Only native-only matched'])
    for name in COLLECTIONS:
        out.writerow([name]+[total(aux,collection=name,**f) for f in columns])
    out.writerow(['Total']+[total(aux,**f) for f in columns])
    for bench,cat in itertools.product(BENCH,CATS[:2]):
        f={'benchmark':bench,'containment_category':cat}
        a=total(aux,**f); w=total(aux,collection='wikipedia',**f)
        print(f'{bench} / {cat}: {a-w} of {a} hybrid auxiliary slots from non-Wikipedia collections.')
    for arm in ARMS:
        f={'arm':arm,'retrieval_method':'native'}
        print(f"{arm}: {total(slots,collection='wikipedia',**f)} of {total(slots,**f)} native slots from Wikipedia.")
    print('Selected slots, including repetitions. No answer-support or accuracy inference.')
if __name__=='__main__':main()
