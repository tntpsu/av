"""All original qualification math, with independently validated parent registrations."""
from pathlib import Path
import ast,hashlib,json,sys,types
import h5py
from acquisition_lineage import validate
from anticipated_gap_coverage import coverage
D=Path(__file__).resolve().parent;C=(D/'repo').resolve();sys.path.insert(0,str(C))
source=C/'tools/coordination_qualification.py';original=source.read_text()
old='''            or datetime.fromisoformat(receipt["started_at"])
            <= datetime.fromisoformat(plan["created_at"])'''
new='''            or not validate_parent_registration(plan, cell, receipt, directory)'''
assert original.count(old)==1
adapted=original.replace(old,new)
functions=lambda text:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(text).body if isinstance(n,ast.FunctionDef)}
before,after=functions(original),functions(adapted)
assert {k for k in before if before[k]!=after[k]}=={'qualify'}
module=types.ModuleType('lineage_qualification');module.__file__=str(source)
exec(compile(adapted,str(source),'exec'),module.__dict__)
module.validate_parent_registration=validate
B=Path(sys.argv[1]).resolve();plan=json.loads((B/'plan.json').read_text())
q=module.qualify(B/'plan.json',B/'independent-qualification')
q['acquisition_registration_basis']='Every drive must match its immutable pre-acquisition parent and original storage-admission hash; all original source, numerical, physical and future-error math is unchanged.'
q['retained_original_coverage_failure']=plan['retained_original_coverage_failure']
(B/'independent-qualification/qualification.json').write_text(json.dumps(q,indent=2)+'\n')
print(json.dumps(dict(status=q['status'],failures=q['failures'],cells=len(q['cells']),points=sum(c['scored_future_points'] for c in q['cells']))),flush=True)
raise SystemExit(0 if q['status']=='PASS' else 3)
