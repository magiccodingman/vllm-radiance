"""Materialize isolated 2.13 host and plugin sources without touching the checkout."""
import pathlib
import shutil
import subprocess
import sys

Path = pathlib.Path
HERE = Path(__file__).resolve().parent
QAD = HERE.parent / "qad-iqr"
META = HERE.parent / "muse-meta"
PIN = "fdf733d9307ee462d1ac270973b7b7c18fde8609"


def patch(root, name):
    subprocess.run(["patch", "-F0", "--batch", "-p1", "-i", HERE / name],
                   cwd=root, check=True)


def replace(text, anchor, replacement):
    if text.count(anchor) != 1:
        raise ValueError(f"review anchor {anchor}")
    return text.replace(anchor, replacement)


def prepare(repo, out):
    head = subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True)
    if head.strip() != PIN:
        raise ValueError("expected standalone Radiance 2.13.0 at " + PIN)
    out.mkdir()
    src = out / "src"
    src.mkdir()
    with subprocess.Popen(["git", "-C", repo, "archive", PIN], stdout=subprocess.PIPE) as p:
        subprocess.run(["tar", "-xf", "-", "-C", src], stdin=p.stdout, check=True)
        if p.wait():
            raise RuntimeError("git archive failed")
    patch(src, "core.patch")
    test = src / "tests/lora_test.cpp"
    test.write_text(replace(test.read_text(), "RAD_TEST_MAIN()",
                            (HERE / "lora.inc").read_text() + "\nRAD_TEST_MAIN()"))
    shutil.copy(META / "spec/auto/muse_policy.h", src / "core")
    # Only the efficient auto plugin sees the restricted 16/8/4/2 drafter.
    private = out / "private/arch"
    private.mkdir(parents=True)
    shutil.copy(src / "arch/common/rad_block_dflash2.h", private)
    patch(out / "private", "private.patch")
    (out / "include").mkdir()
    (out / "include/arch").symlink_to("../src/arch/common")
    for f in ("projection.inc", "museqad.hip", "trellis_partition.h"):
        shutil.copy(QAD / f, out)
    shutil.copy(META / "efficient_head.hip", out)
    subprocess.run([sys.executable, META / "build_head.py", out], check=True)

    muse = (src / "arch/museglimmer/museglimmer.cpp").read_text()
    token = 'm.w_tok = decl_w(b, nm.f("token_embd.weight"), RAD_BF16,'
    muse = replace(muse, token, token.replace(
        "RAD_BF16", 'weight_codes_dtype(b, nm.f("token_embd.weight"), RAD_BF16)'))
    # 2.13 already wires both FFN spans. Its rotation-only splitter cannot
    # guarantee whole trellis runs. Use the old LCM planner on V4 only.
    anchor = "    if (m.rotated_i8 && g.world > 1 && g.n_ff_all % m.rot_group == 0 &&"
    plan = (QAD / "muse_ffn.inc").read_text()
    plan = plan[plan.index("    if (m.iqr_v4)"):]
    muse = replace(muse, anchor, plan.rstrip() + " else " + anchor.lstrip())
    anchor = "        if (m.calib.records(l)) {"
    muse = replace(muse, anchor, anchor + "\n            if (ff_hi) return RAD_E_UNSUPPORTED;")
    muse = '#include "trellis_partition.h"\n' + muse
    (out / "packed.cpp").write_text(muse)
    # 2.13 now declares dlog after on_wire. Select the target before declare
    # to avoid a second buffer and a separate draft vocabulary allocation.
    anchor = "            o.allow_couple = true;"
    muse = replace(muse, anchor, (HERE / "shared.inc").read_text() + anchor)
    (out / "shared.cpp").write_text(muse)
    # Only the draft projection reader accepts BF16-scaled FP8 here.
    fp = out / "fp8/arch"
    fp.mkdir(parents=True)
    linear = (src / "arch/common/rad_linear.h").read_text()
    gate = 'if (const char* gone = linear_retired(enc)) return linear_refuse_retired(wn, gone);'
    linear = replace(linear, gate, """if (const char* gone = linear_retired(enc)) {
                const auto* scale = rad_enc_plane(&enc, "scale");
                if (std::strncmp(wn, "dflash.", 7) || std::strcmp(gone, "block fp8") ||
                    !scale || scale->dtype != RAD_BF16) return linear_refuse_retired(wn, gone);
            }""")
    (fp / "rad_linear.h").write_text(linear)
    header = (src / "arch/common/rad_block_dflash2.h").read_text()
    short = "    dc.short_block = o.short_block ? 1 : 0;"
    for rows in (2, 8):
        variant = out / f"short{rows}/arch"
        variant.mkdir(parents=True)
        (variant / "rad_block_dflash2.h").write_text(
            replace(header, short, short + f"\n    dc.short_rows = {rows};"))
    fold = """op_gug[i] = decl_gated_fold(b, qrows, 2 * g.n_ff, g.n_embd, w_gu[i].w, w_gu[i].s,
                                        {w.h2q, w.h2s}, {w.ffq, w.ffs}, &gated_rows);"""
    (fp / "rad_block_dflash2.h").write_text(replace(header, fold, "op_gug[i] = 0;"))
    llama = (src / "arch/llama_fp8/llama_fp8.cpp").read_text()
    anchor = '    m.loop_final_norm = m.n_loops > 1 && !rad_meta_geti(meta, "skip_loop_final_norm", 0);'
    llama = replace(llama, anchor, anchor + """
    if (meta->arch_id && !std::strcmp(meta->arch_id, "nanbeige") &&
        g.n_embd == 3072 && g.n_head == 48 && g.n_head_kv == 8 && g.head_dim == 128 &&
        m.n_phys == 22 && m.n_loops == 2 && g.world == 1) g.native_fp = true;""")
    (out / "llama.cpp").write_text(llama)


if __name__ == "__main__":
    prepare(*(Path(arg).resolve() for arg in sys.argv[1:]))
