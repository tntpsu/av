"""Prospective source decoder revision; original grading/math gates unchanged."""
import ast


def adapt_grader(text):
    tree=ast.parse(text)
    node=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='native_traffic')
    lines=text.splitlines(keepends=True)
    lines[node.lineno-1:node.end_lineno]=['''def native_traffic(f, i, lane_count):
    # The new native desired values are selected with the same nearest actor.
    # The reader preserves exact legacy semantics and rejects malformed v1.
    from tools.lane_traffic_source import native_lane_traffic
    return native_lane_traffic(f, i, lane_count)
''']
    result=''.join(lines)
    functions=lambda s:{n.name:ast.dump(n,include_attributes=False) for n in ast.parse(s).body if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef))}
    before,after=functions(text),functions(result)
    assert set(before)==set(after)
    assert {k for k in before if before[k]!=after[k]}=={'native_traffic'}
    return result
