import requests,json,os,time,concurrent.futures,pathlib,hashlib
repo=json.load(open('pins.json'))
files=[x for x in repo['siblings'] if x['rfilename'].endswith('IQ3_XXS.gguf') or x['rfilename'].startswith('dflash-')]
assert len(files)==2
chunk=64*1024**2
for f in files:
 p=pathlib.Path(f['rfilename']).name
 url=f"https://huggingface.co/{repo['id']}/resolve/{repo['sha']}/{f['rfilename']}"
 size=f['size']
 if os.path.exists(p) and hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()==f['lfs']['sha256']:continue
 fd=os.open(p+'.part',os.O_RDWR|os.O_CREAT,0o644)
 os.ftruncate(fd,size)
 log=pathlib.Path(p+'.ranges')
 done=set(map(int,log.read_text().split())) if log.exists() else set()
 def get(start):
  end=min(start+chunk,size)-1
  for i in range(12):
   try:
    with requests.get(url,headers={'Range':f'bytes={start}-{end}'},stream=True,timeout=(10,40)) as r:
     assert r.status_code==206 and r.headers['Content-Range']==f'bytes {start}-{end}/{size}',r.status_code
     offset=start
     for b in r.iter_content(1024**2):
      assert os.pwrite(fd,b,offset)==len(b)
      offset+=len(b)
     assert offset==end+1
    return start
   except Exception as e:
    print(start,type(e),r.status_code if 'r' in locals() else '',flush=True)
    time.sleep(min(30,2**i))
  raise RuntimeError(start)
 with concurrent.futures.ThreadPoolExecutor(8) as pool, log.open('a') as out:
  for task in concurrent.futures.as_completed([pool.submit(get,x) for x in range(0,size,chunk) if x not in done]):
   print(task.result(),file=out,flush=True)
 os.fsync(fd)
 os.close(fd)
 digest=hashlib.file_digest(open(p+'.part','rb'),'sha256').hexdigest()
 assert digest==f['lfs']['sha256'],digest
 os.rename(p+'.part',p)
 print(p,digest,flush=True)
