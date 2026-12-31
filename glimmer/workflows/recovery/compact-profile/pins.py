import hashlib, json, os
from pathlib import Path
here = Path(__file__).resolve().parent
native = here.parent/'native'
build = native/'build/bin'
pilot = here.parents[1]/'glimmer-pilot'
compact = here.parent/'compact'
target = next(pilot.glob('*IQ3_XXS.gguf'))
draft = {'q':compact/'matched-Q4_K.gguf','w':compact/'w1a8-Q4_K.gguf'}
fixture = here.parent/'compression/native-input.bin'
def digest(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def identity(path):
    st = path.stat()
    return [st.st_ino,st.st_size,st.st_mtime_ns]
def check():
    for p, row in json.loads((here/'pins.json').read_text()).items():
        assert identity(Path(p)) == row[0]
if __name__=='__main__':
    paths = [*draft.values(),fixture,build/'llama-server',*[p for p in build.glob('lib*.so*') if not p.is_symlink()],target]
    values = {}
    for p in paths:
        before = identity(p)
        values[str(p)] = [before,digest(p)]
        assert identity(p)==before
        print(p.name,values[str(p)][1],flush=True)
    for p, ref in [(target,json.loads((pilot/'gguf-audit.json').read_text())[target.name]['sha256']),(draft['w'],json.loads((compact/'audit.json').read_text())['Q4_K']['sha256']),(draft['q'],json.loads((compact/'matched-Q4_K.json').read_text())['sha256']),(fixture,json.loads((compact/'Q4_K-native.json').read_text())['input_sha256'])]:
        assert values[str(p)][1]==ref
    (here/'pins.json').write_text(json.dumps(values,indent=2))
