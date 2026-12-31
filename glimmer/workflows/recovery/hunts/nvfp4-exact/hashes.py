from pathlib import Path
import hashlib,sys
for run in sys.argv[1:]:
    p=Path(run)
    assert run in ['nve03','nve04','nve05','nve06']
    for f in sorted(p.glob('time-*/*')):
        if not f.name.isdigit(): continue
        assert f.stat().st_size==int(f.name)*202048*4
        with f.open('rb') as stream:
            h=hashlib.file_digest(stream,'sha256').hexdigest()
        print(h,f)
