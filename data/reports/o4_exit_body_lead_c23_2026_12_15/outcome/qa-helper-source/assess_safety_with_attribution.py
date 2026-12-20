"""Original safety grading plus a separately registered named-rear check."""
from pathlib import Path
import json,sys
D=Path(__file__).resolve().parent;sys.path[:0]=[str(D),str(D/'repo')]
import assess_baseline_v2 as baseline
from ssd_native_capture import check_source
from named_rear_attribution import analyze

def main(base,name):
    baseline.main(base,name)
    plan=json.loads((base/'plan.json').read_text());check_source(plan)
    out=base/name;receipt=json.loads((out/'receipt.json').read_text());case=receipt['cell']['case']
    report=json.loads((out/'assessment-v2/report.json').read_text())
    if case['id']=='fast_rear_future_unsafe':
        extra=analyze(receipt['recordings'][0]['path'],case['roles'],plan['model_qualification_sha256'])
        (out/'named-rear-attribution.json').write_text(json.dumps(extra,indent=2)+'\n')
        report['named_rear_attribution']=extra
        report['failures'].extend(extra['failures'])
    if case['id']=='ordinary_gap_control':
        from ordinary_flow_proof import analyze as ordinary_proof
        extra=ordinary_proof(receipt['recordings'][0]['path'])
        report['ordinary_flow_proof']=extra;report['failures'].extend(extra['failures'])
        (out/'ordinary-flow-proof.json').write_text(json.dumps(extra,indent=2)+'\n')
    report['status']='NOT_MET' if report['failures'] else 'PASS'
    report['original_assessment_retained']=str(out/'assessment-v2/report.json')
    target=out/'assessment-v3';target.mkdir(exist_ok=False)
    (target/'report.json').write_text(json.dumps(report,indent=2)+'\n');check_source(plan)
    print('ADDITIONAL_ATTRIBUTION_GRADE',name,report['status'],report['failures'],flush=True)
    return 0 if report['status']=='PASS' else 3

if __name__=='__main__':raise SystemExit(main(Path(sys.argv[1]).resolve(),sys.argv[2]))
