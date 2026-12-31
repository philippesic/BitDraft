import json
import os
import shutil
import subprocess
from pathlib import Path

root = Path(__file__).resolve().parent
base = root.parents[1]/'integrated'
build = root/'build'
src = root/'src'
cuda = Path('ggml/src/ggml-cuda')
build.mkdir()
os.environ.update(CUDA_VISIBLE_DEVICES='', TMPDIR=str(build))
shutil.copytree(base/'src/ggml', src/'ggml', dirs_exist_ok=True, symlinks=True)
shutil.copytree(base/'build/bin',build/'bin',symlinks=True)
shutil.copytree(base/'build'/cuda/'CMakeFiles',build/cuda/'CMakeFiles',symlinks=True)
patch = root.parent/'nvfp4-exact/after-dc-tile.patch'
subprocess.run(['patch','-F0','-p1','-i',patch],cwd=src,check=True)
mm = src/cuda/'mm.cu'
text = mm.read_text()
key = '    auto & dc = bitdraft_dc_get_counters();'
assert 'static bool nvfp4_dc(' in text and text.index(key)>text.index('static bool nvfp4_dc(')
counters = r'''    struct live_dispatch {
        std::atomic<long> body[33]{}, raw[33]{}, head[33]{};
        ~live_dispatch() {
            for (int n=5;n<=32;n++) if (body[n] || raw[n] || head[n])
                std::fprintf(stderr,"live_exact width=%d body=%ld raw=%ld head=%ld\n", n,
                    body[n].load(), raw[n].load(), head[n].load());
        }
    };
    static live_dispatch counts;
    auto & counter = strcmp(x->name,"output.weight") ? counts.body[width] :
                     !strcmp(dst->name,"result_output") ? counts.raw[width] : counts.head[width];
    counter.fetch_add(1, std::memory_order_relaxed);
'''
mm.write_text(text.replace(key,counters+key,1))
entries = json.loads((base/'build/compile_commands.json').read_text())
commands = []
for unit in ['mm.cu','ggml-cuda.cu']:
    item = next(x for x in entries if Path(x['file'])==base/'src'/cuda/unit)
    commands.append(item['command'].replace(str(base),str(root)))
link = subprocess.check_output(['ninja','-C',base/'build','-t','commands','bin/libggml-cuda.so.1.3.0'],text=True).splitlines()[-1]
assert 'bin/libggml-cuda.so.1.3.0' in link and 'mm.cu.o' in link and 'ggml-cuda.cu.o' in link
commands.append(link.replace(str(base),str(root)))
script = build/'commands.sh'
script.write_text('set -euo pipefail\n'+'\n'.join(commands)+'\n')
subprocess.run(['bash',script],cwd=build,check=True)
env = dict(os.environ,LD_LIBRARY_PATH=str(build/'bin'))
libs = subprocess.check_output(['ldd',build/'bin/llama-server'],text=True,env=env)
print(libs)
for line in libs.splitlines():
    if line.strip().startswith(('libggml','libllama','libmtmd')):
        assert str(build/'bin') in line
assert 'not found' not in libs
files = [p for p in (build/'bin').iterdir() if p.is_file() and not p.is_symlink()]
for p in files:
    assert (p.read_bytes() == (base/'build/bin'/p.name).read_bytes()) == (not p.name.startswith('libggml-cuda'))
with (root/'guarded.sha256').open('x') as f:
    subprocess.run(['sha256sum',*sorted(p.relative_to(root) for p in files),script.relative_to(root),
                    *(mm.parent.relative_to(root)/p for p in ['mm.cu','ggml-cuda.cu','decode-consistent.cuh'])],cwd=root,stdout=f,check=True)
print('BUILD_OK')
