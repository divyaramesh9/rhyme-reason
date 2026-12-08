#!/usr/bin/env python3
"""Completeness checker for final/staged experiment runs.

Reports missing response/failure coverage, eval coverage, and unresolved
outcomes without altering anything. Intended for both the bounded smoke test
and final execution checkpoints.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import common
import score_answers as sa

def parse_spec(x):
    if '=' in x:
        k,p=x.split('=',1); return k,Path(p)
    p=Path(x); return p.name,p

def check_run(label,path):
    cfg=json.loads((path/'run_config.json').read_text())
    compat=cfg['compatibility']
    responses=common.read_jsonl(path/'responses.jsonl')
    failures=common.read_jsonl(path/'failures.jsonl')
    evals=common.read_jsonl(path/'adherence_evals.jsonl')
    pres=common.read_jsonl(path/'preservation_evals.jsonl')
    score=sa.score_run(path)
    attempted={(r['example_id'],r['condition']) for r in responses}
    attempted|={(f['example_id'],f['condition']) for f in failures}
    missing=[]
    # score_run already computes expected/not_attempted using manifest+conditions
    missing=score['not_attempted']
    poetic=[r for r in responses if r['condition'] in ('anaphora','epistrophe','alliteration','rhyme_scheme','meter')]
    by_pair={}
    for e in evals:
        by_pair.setdefault((e.get('example_id'),e.get('condition')),[]).append(e)
    eval_missing=[]; unresolved_items=[]
    for r in poetic:
        key=(r['example_id'],r['condition']); es=by_pair.get(key,[])
        heur=[e for e in es if e.get('source')=='heuristic']
        if not heur:
            eval_missing.append(key); continue
        needs=bool(heur[-1].get('needs_judge'))
        resolved=any(e.get('source')=='llm_judge' and e.get('processing_status')=='resolved' for e in es)
        if needs and not resolved:
            unresolved_items.append(key)
    unresolved=len(unresolved_items)
    return {'label':label,'run_dir':str(path),'input_mode':compat.get('input_mode','direct'),
            'expected_pairs':score['expected_pairs'],'responses':len(responses),
            'failure_rows':len(failures),'not_attempted_pairs':len(missing),
            'not_attempted':missing,'poetic_missing_heuristic_eval':len(eval_missing),
            'poetic_items_needing_judge_without_resolved_verdict':unresolved,
            'preservation_records':len(pres)}

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('runs',nargs='+')
    ap.add_argument('--out',type=Path,default=None)
    a=ap.parse_args(); rows=[check_run(*parse_spec(x)) for x in a.runs]
    text=json.dumps(rows,indent=2,ensure_ascii=False)+'\n'
    if a.out:
        a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(text)
    print(text,end='')
    bad=sum(r['not_attempted_pairs']+r['poetic_missing_heuristic_eval'] for r in rows)
    return 0 if bad==0 else 2
if __name__=='__main__': sys.exit(main())
