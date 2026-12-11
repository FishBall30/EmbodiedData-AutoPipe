"""One fixed asset at a time, bounded concurrent verified ranges and honest resume."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
import importlib.util
import json
import os
from pathlib import Path
import ssl
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

ROOT=Path(__file__).resolve().parents[1]
SPEC=importlib.util.spec_from_file_location('fixed_fetch',ROOT/'scripts/fetch_completion_assets.py')
base=importlib.util.module_from_spec(SPEC);SPEC.loader.exec_module(base)
CHUNK=base.CHUNK  # Same verified 8 MiB cache, compatible with the serial attempt.

def reuse_chunk(chunks,number,start,end,total):
    path=chunks/f'{number:06d}.chunk';receipt=chunks/f'{number:06d}.json'
    if not path.exists()and not receipt.exists():return None
    if not path.is_file()or not receipt.is_file():raise ValueError('incomplete canonical chunk requires review')
    record=json.loads(receipt.read_text())
    if record.get('range')!=[start,end,total]or path.stat().st_size!=end-start+1 or base.digest(path)!=record.get('sha256'):raise ValueError('resume range/length/hash mismatch')
    return {'chunk':number,'range':[start,end,total],'sha256':record['sha256'],'status':'reused_verified','reused_from_run_id':record.get('run_id')}

def fetch_file(alias,resource,entry,context,directory,run_id,deadline,workers):
    target=base.safe(base.safe(ROOT,resource['directory']),entry['path'])
    if target.exists():return {'resource':alias,'path':entry['path'],'status':'existing_verified','sha256':base.verify(target,entry),'size_bytes':entry['size_bytes']}
    total=entry['size_bytes'];identity=entry.get('sha256',entry.get('git_blob_sha1'))
    chunks=ROOT/'artifacts/downloads/completion'/alias/identity;chunks.mkdir(parents=True,exist_ok=True)
    prefix='datasets/'if resource['kind']=='dataset'else''
    canonical=f"https://huggingface.co/{prefix}{resource['repo_id']}/resolve/{resource['revision']}/{entry['path']}"
    lock=threading.Lock();stop=threading.Event();completed=[];pending=[];started=time.monotonic()
    def log(record):
        with lock:
            with (directory/'attempts.jsonl').open('a',encoding='utf-8',newline='\n')as stream:stream.write(json.dumps(record)+'\n')
    def worker(number,start,end):
        opener=urllib.request.build_opener(base.Redirect(),urllib.request.HTTPSHandler(context=context))
        for attempt in range(3):
            if stop.is_set():raise RuntimeError('cancelled after another range failed')
            if time.monotonic()>=deadline:raise TimeoutError('total asset deadline')
            temporary=chunks/f'{number:06d}.{run_id}.parallel-attempt-{attempt}.partial'
            event={'resource':alias,'path':entry['path'],'chunk':number,'range':[start,end,total],'attempt':attempt+1,'started_at':base.now()}
            attempt_start=time.monotonic()
            try:
                headers={'User-Agent':'EmbodiedData-AutoPipe-pinned-research/parallel-v1'}
                if total>CHUNK:headers['Range']=f'bytes={start}-{end}'
                request=urllib.request.Request(canonical+f'?download=true&cachebust={run_id}-{number}-{attempt}',headers=headers)
                with opener.open(request,timeout=90)as response,temporary.open('xb')as stream:
                    if total>CHUNK:base.validate_range(response.status,response.headers.get('Content-Range'),start,end,total)
                    elif response.status!=200:raise ValueError('small asset status mismatch')
                    remaining=end-start+1
                    while remaining:
                        if stop.is_set():raise RuntimeError('cancelled after range failure')
                        if time.monotonic()>=deadline:raise TimeoutError('total asset deadline')
                        block=response.read(min(1024*1024,remaining))
                        if not block:raise OSError('short response')
                        stream.write(block);stream.flush();remaining-=len(block)
                    if response.read(1):raise ValueError('response too long')
                    event.update(http_status=response.status,final_host=urllib.parse.urlsplit(response.geturl()).hostname)
                actual=base.digest(temporary);os.link(temporary,chunks/f'{number:06d}.chunk');temporary.unlink()
                base.write(chunks/f'{number:06d}.json',{'range':[start,end,total],'sha256':actual,'verified_at':base.now(),'run_id':run_id})
                event.update(status='downloaded_verified_chunk',sha256=actual,finished_at=base.now(),elapsed_seconds=time.monotonic()-attempt_start)
                log(event);return event
            except Exception as error:
                event.update(status='failed',error=base.error_details(error),finished_at=base.now(),elapsed_seconds=time.monotonic()-attempt_start);log(event)
                if isinstance(error,urllib.error.HTTPError):error.close()
                if attempt==2 or not base.retryable(error):raise
                time.sleep(min(2**attempt,4))
    for number,start in enumerate(range(0,total,CHUNK)):
        end=min(start+CHUNK,total)-1;previous=reuse_chunk(chunks,number,start,end,total)
        if previous:
            completed.append(previous);log({'resource':alias,'path':entry['path'],**previous,'verified_at':base.now()})
        else:pending.append((number,start,end))
    try:
        with ThreadPoolExecutor(max_workers=workers)as executor:
            futures=[executor.submit(worker,*item)for item in pending]
            try:
                for future in as_completed(futures):completed.append(future.result())
            except BaseException:
                stop.set()
                for future in futures:future.cancel()
                raise
    finally:stop.set()
    if sorted(record['chunk']for record in completed)!=list(range((total+CHUNK-1)//CHUNK)):raise ValueError('completed ranges do not cover asset')
    target.parent.mkdir(parents=True,exist_ok=True);temporary=target.with_name(target.name+'.assembling-'+run_id)
    with temporary.open('xb')as output:
        for number in range(len(completed)):
            with (chunks/f'{number:06d}.chunk').open('rb')as source:
                while block:=source.read(1024*1024):output.write(block)
    actual=base.verify(temporary,entry);os.link(temporary,target);temporary.unlink()
    return {'resource':alias,'path':entry['path'],'status':'downloaded_verified','sha256':actual,'size_bytes':total,'chunks':len(completed),
            'reused_chunks':sum(c['status']=='reused_verified'for c in completed),'elapsed_seconds':time.monotonic()-started,'newly_downloaded_bytes':sum(end-start+1 for _,start,end in pending)}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--resources',nargs='+',choices=sorted(base.RESOURCES),required=True)
    parser.add_argument('--output',type=Path,required=True);parser.add_argument('--workers',type=int,default=4);parser.add_argument('--deadline-seconds',type=int,default=14400)
    parser.add_argument('--ca-bundle',type=Path,default=base.DEFAULT_CA);args=parser.parse_args()
    if not 1<=args.workers<=8 or not 60<=args.deadline_seconds<=43200:parser.error('bounded workers/deadline required')
    manifest=base.read_manifest();directory=args.output.resolve();directory.mkdir(parents=True,exist_ok=False)
    sources={Path(__file__).name:Path(__file__), 'fetch_completion_assets.py':Path(base.__file__),'completion_assets.json':base.MANIFEST}
    hashes={name:base.digest(path)for name,path in sources.items()}
    for name,path in sources.items():(directory/name).write_bytes(path.read_bytes())
    started=time.monotonic();run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    record={'status':'running','started_at':base.now(),'command':[sys.executable,*sys.argv],'input_hashes':hashes,'workers':args.workers,'chunk_bytes':CHUNK,
            'max_asset_flows':1,'deadline_seconds':args.deadline_seconds,'tls_verification':True,'ca_bundle':str(args.ca_bundle.resolve()),'files':[]}
    base.write(directory/'run.json',record)
    try:
        context=ssl.create_default_context(cafile=str(args.ca_bundle))
        for alias in args.resources:
            for entry in manifest['resources'][alias]['files']:
                item=fetch_file(alias,manifest['resources'][alias],entry,context,directory,run_id,started+args.deadline_seconds,args.workers)
                record['files'].append(item);base.write(directory/'run.json',record)
                print(json.dumps(item),flush=True)
        if any(base.digest(path)!=hashes[name]for name,path in sources.items()):raise ValueError('downloader inputs changed')
        record.update(status='completed',exit_code=0)
    except Exception as error:record.update(status='failed',exit_code=1,error=base.error_details(error))
    record.update(finished_at=base.now(),elapsed_seconds=time.monotonic()-started);base.write(directory/'run.json',record)
    print(json.dumps({'record':str(directory/'run.json'),'status':record['status']}),flush=True);return record['exit_code']
if __name__=='__main__':raise SystemExit(main())
