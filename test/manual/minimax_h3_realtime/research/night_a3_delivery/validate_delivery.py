"""Host-only delivery checks; never import an accelerator runtime."""
import json
from pathlib import Path
import re
import subprocess

ROOT=Path(__file__).resolve().parent
# Run the original script from the campaign root containing the five named worktrees.
RUFF='/home/orangeredeng/code/sglang/.venv/bin/ruff'
BASE='6d19984e45d140b99e10a90296b0bd0ca7556389'

def run(args,cwd):
    result=subprocess.run(args,cwd=cwd,text=True,stdout=subprocess.PIPE,stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f'{args}: {result.stdout}')
    return result.stdout.strip()

for lane in ('common','r1','r2','r3','r4'):
    checkout=ROOT/f'sglang-h3-night-{lane}'
    names=set(run(['git','diff','--name-only',BASE],checkout).splitlines())
    names.update(run(['git','ls-files','--others','--exclude-standard'],checkout).splitlines())
    python=[]
    embedded=0
    for name in sorted(names):
        path=checkout/name
        if name.endswith('.py'):
            compile(path.read_text(),name,'exec')
            python.append(name)
        if name.endswith('.sh'):
            run(['bash','-n',name],checkout)
            pattern=r"^[^\n]*<<'(?P<tag>PY\w*)'\n(?P<body>.*?)^(?P=tag)$"
            for match in re.finditer(pattern,path.read_text(),re.MULTILINE|re.DOTALL):
                compile(match['body'],f'{name}:{match["tag"]}','exec')
                embedded+=1
    run([RUFF,'check',*python],checkout)
    run(['git','diff','--check',BASE],checkout)
    matrix=run(['python3','test/manual/minimax_h3_realtime/research/validate_night_a3_plan.py'],checkout)
    record=dict(lane=lane,python_files=len(python),embedded_python=embedded,ruff='pass',compile='pass',bash='pass',matrix=matrix,diff_check='pass')
    (ROOT/'validation'/f'{lane}-static.json').write_text(json.dumps(record,indent=2)+'\n')
    print(json.dumps(record))
