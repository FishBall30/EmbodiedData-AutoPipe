"""Create this repo's separate CUDA VLM environment from hash-locked wheels."""
from datetime import datetime,timezone
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
ROOT=Path(__file__).resolve().parents[1]
LOCK=ROOT/'requirements/vlm.lock.txt'
TORCH_HASH='d6c21797ff75271b4fbdd905e2d703be4ecea5ea5bbdde4d1c201e9c71bc411d'
def now():return datetime.now(timezone.utc).isoformat()
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb')as source:
        while block:=source.read(1024*1024):h.update(block)
    return h.hexdigest()
def write(path,value):path.write_text(json.dumps(value,indent=2)+'\n',encoding='utf-8',newline='\n')
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--torch-wheel',type=Path)
    parser.add_argument('--resume-from',type=Path,help='Resume this repo environment after an explicitly recorded failed setup')
    parser.add_argument('--ca-bundle',type=Path,default=Path('C:/Program Files/Git/ucrt64/etc/ssl/certs/ca-bundle.crt'))
    args=parser.parse_args();directory=args.output.resolve();directory.mkdir(parents=True,exist_ok=False)
    if not args.ca_bundle.is_file():parser.error('trusted CA bundle missing')
    env=ROOT/'.venv-vlm';python=env/'Scripts/python.exe'
    record={'status':'running','started_at':now(),'command':[sys.executable,*sys.argv],'target_environment':'.venv-vlm','lock_sha256':sha(LOCK),'script_sha256':sha(__file__),'ca_bundle_sha256':sha(args.ca_bundle),'tls_verification':True,'steps':[]}
    (directory/'setup_vlm.executed.py').write_bytes(Path(__file__).read_bytes());(directory/'vlm.executed.lock.txt').write_bytes(LOCK.read_bytes())
    write(directory/'run.json',record)
    def step(name,command):
        item={'name':name,'command':command,'started_at':now()};started=time.monotonic()
        with (directory/(name+'.stdout.txt')).open('xb')as stdout,(directory/(name+'.stderr.txt')).open('xb')as stderr:
            try:code=subprocess.run(command,cwd=ROOT,stdout=stdout,stderr=stderr,timeout=3600,check=False).returncode
            except subprocess.TimeoutExpired:code=124
        item.update(exit_code=code,finished_at=now(),elapsed_seconds=time.monotonic()-started,stdout_sha256=sha(directory/(name+'.stdout.txt')),stderr_sha256=sha(directory/(name+'.stderr.txt')))
        record['steps'].append(item);write(directory/'run.json',record)
        if code:raise RuntimeError(name+' failed; original streams preserved')
    try:
        if args.resume_from:
            previous=args.resume_from.resolve()
            old=json.loads(previous.read_text(encoding='utf-8'))
            if old.get('status')!='failed' or old.get('target_environment')!='.venv-vlm' or not python.is_file():raise ValueError('resume requires a failed matching environment record')
            create=next((item for item in old.get('steps',[])if item.get('name')=='create'),None)
            if not create or create.get('exit_code')!=0 or Path(create['command'][-1]).resolve()!=env.resolve():raise ValueError('resume environment identity does not match')
            record['resumed_failed_setup']={'record':str(previous),'sha256':sha(previous),'old_lock_sha256':old['lock_sha256'],'original_failure_preserved':True}
            step('existing_versions',[str(python),'-m','pip','list','--format=json'])
        else:
            if env.exists():raise FileExistsError('refuse to alter an existing environment without a failed receipt')
            step('create',[sys.executable,'-m','venv',str(env)])
        pip=[str(python),'-m','pip','install','--only-binary=:all:','--index-url','https://pypi.org/simple','--cert',str(args.ca_bundle)]
        if args.torch_wheel:
            wheel=args.torch_wheel.resolve()
            if wheel.name!='torch-2.11.0+cu128-cp314-cp314-win_amd64.whl'or wheel.stat().st_size!=2770971557 or sha(wheel)!=TORCH_HASH:raise ValueError('local CUDA wheel does not match fixed official asset')
            record['cuda_wheel']={'path':str(wheel),'sha256':TORCH_HASH,'size_bytes':wheel.stat().st_size,'origin':'fixed official PyTorch URL in lock; reused local verified bytes'}
            local=directory/'torch-local.requirements.txt';local.write_text(wheel.as_uri()+' --hash=sha256:'+TORCH_HASH+'\n',encoding='utf-8')
            step('torch_cached',pip+['--require-hashes','--no-deps','-r',str(local)])
            remaining=directory/'remaining.requirements.txt';remaining.write_text('\n'.join(line for line in LOCK.read_text().splitlines()if not line.startswith('torch @'))+'\n',encoding='utf-8')
            step('dependencies',pip+['--require-hashes','--no-deps','-r',str(remaining)])
        else:step('all_dependencies',pip+['--require-hashes','--no-deps','-r',str(LOCK)])
        step('pip_check',[str(python),'-m','pip','check'])
        code="import json,torch,torchvision,transformers,numpy,PIL;from transformers import Qwen2_5_VLForConditionalGeneration,AutoProcessor;assert torch.__version__=='2.11.0+cu128';assert torchvision.__version__.split('+')[0]=='0.26.0';assert transformers.__version__=='4.57.6';print(json.dumps({'torch':torch.__version__,'torchvision':torchvision.__version__,'transformers':transformers.__version__,'numpy':numpy.__version__,'pillow':PIL.__version__,'cuda_available':torch.cuda.is_available(),'qwen_class_import':True,'model_loaded':False,'GPU_forward_executed':False}))"
        step('imports',[str(python),'-c',code])
        step('versions',[str(python),'-m','pip','list','--format=json'])
        if sha(LOCK)!=record['lock_sha256']or sha(__file__)!=record['script_sha256']:raise RuntimeError('setup inputs changed')
        record.update(status='completed',exit_code=0)
    except Exception as error:record.update(status='failed',exit_code=1,error={'type':type(error).__name__,'message':str(error)})
    record['finished_at']=now();write(directory/'run.json',record);print(json.dumps({'record':str(directory/'run.json'),'status':record['status']}),flush=True);return record['exit_code']
if __name__=='__main__':raise SystemExit(main())
