from build import D, B, commands, run

U = D / "unary"
U.mkdir(exist_ok=True)
model = B.parent / "src/src/models/dflash2.cpp"
unity = B / "src/CMakeFiles/llama.dir/Unity/unity_2_cxx.cxx"
old = "return ggml_pad(ctx0, row, n_embd - row_used, 0, 0, 0);"
new = "return ggml_pad(ctx0, ggml_concat(ctx0, row, unary_run, 0), n_embd - row_used - top_k, 0, 0, 0);"
assert model.read_text().count(old) == 1
(U / model.name).write_text(model.read_text().replace(old, new))
(U / unity.name).write_text(unity.read_text().replace(str(model), str(U / model.name)))


def library(name, obj, src, inc):
    lines = commands(name + ".so")
    cc, link = [v for v in lines if obj in v]
    run(cc[: cc.index("-MD")] + ["-I" + str(inc), "-o", U / (src.name + ".o"), "-c", src])
    args = [a for a in link[2:-2] if not a.startswith("-Wl,--dependency-file=")]
    args[args.index("-o") + 1] = U / (name + ".so.1")
    run(
        [
            (U / (src.name + ".o") if a == obj else B / a)
            if isinstance(a, str) and a.startswith(("common/", "vendor/", "bin/", "src/"))
            else a
            for a in args
        ]
    )


library("libllama", str(unity.relative_to(B)) + ".o", U / unity.name, model.parent)
spec = (D / "speculative.cpp").read_text()
old = "            if (dense) result.clear();"
assert spec.count(old) == 1
(U / "speculative.cpp").write_text(
    spec.replace(
        old,
        """            static FILE * fu = std::fopen(std::getenv("FM_UNARY"),"wbx");
            for (int z=1; z<=3; ++z) {
                const float * unary = lattice + size_t(z)*n_embd_dec + 272;
                GGML_ASSERT(fu && fwrite(unary,16*sizeof(float),1,fu)==1);
            }
            GGML_ASSERT(fflush(fu)==0);
"""
        + old,
    )
)
library(
    "libllama-common",
    "common/CMakeFiles/llama-common.dir/speculative.cpp.o",
    U / "speculative.cpp",
    B.parent / "src/common",
)
