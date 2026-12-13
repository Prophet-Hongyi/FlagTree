# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Unit tests for HCU buffer.rsrc ABI adaptation and gfx938 LDS-cluster / barrier-vmcnt controls."""

import importlib.util
from pathlib import Path
import pytest

_UTILS_PATH = Path(__file__).resolve().parents[4] / "backend" / "hcu_codegen_utils.py"
_SPEC = importlib.util.spec_from_file_location("hcu_codegen_utils", _UTILS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
hcu_codegen_utils = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(hcu_codegen_utils)

adapt_buffer_rsrc_abi = hcu_codegen_utils.adapt_buffer_rsrc_abi
relax_readonly_barrier_vmcnt = hcu_codegen_utils.relax_readonly_barrier_vmcnt

_SAMPLE_IR_I32 = """\
define amdgpu_kernel void @k(ptr addrspace(1) %0, i32 %n) {
  %r0 = tail call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %0, i16 0, i32 2147483646, i32 159744)
  %r1 = tail call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %0, i16 0, i32 %n, i32 159744)
  ret void
}
declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) readnone, i16, i32, i32) #1
"""

_SAMPLE_IR_I64 = """\
define amdgpu_kernel void @k(ptr addrspace(1) %0) {
  %r0 = tail call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) %0, i16 0, i64 2147483646, i32 159744)
  ret void
}
declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) readnone, i16, i64, i32) #1
"""


def test_adapt_buffer_rsrc_noop_when_matching():
    out, count = adapt_buffer_rsrc_abi(_SAMPLE_IR_I64, "i64")
    assert count == 0
    assert out == _SAMPLE_IR_I64

    out32, count32 = adapt_buffer_rsrc_abi(_SAMPLE_IR_I32, "i32")
    assert count32 == 0
    assert out32 == _SAMPLE_IR_I32

    out_none, count_none = adapt_buffer_rsrc_abi(_SAMPLE_IR_I64, None)
    assert count_none == 0
    assert out_none == _SAMPLE_IR_I64


def test_adapt_buffer_rsrc_i32_to_i64_handles_const_and_ssa():
    out, count = adapt_buffer_rsrc_abi(_SAMPLE_IR_I32, "i64")
    assert count == 2
    assert "i64 2147483646, i32 159744" in out
    assert "%__hcu_buf_nrec64_0 = zext i32 %n to i64" in out
    assert "i64 %__hcu_buf_nrec64_0, i32 159744" in out
    assert "declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) readnone, i16, i64, i32) #1" in out


def test_adapt_buffer_rsrc_i64_to_i32_narrows_proved_u32_and_rejects_dynamic():
    out, count = adapt_buffer_rsrc_abi(_SAMPLE_IR_I64, "i32")
    assert count == 1
    assert "i32 2147483646, i32 159744" in out
    assert "declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1(ptr addrspace(1) readnone, i16, i32, i32) #1" in out

    dyn_ir = _SAMPLE_IR_I64.replace("i64 2147483646", "i64 %dyn_n")
    with pytest.raises(ValueError, match="dynamic i64"):
        adapt_buffer_rsrc_abi(dyn_ir, "i32")

    overflow_ir = _SAMPLE_IR_I64.replace("i64 2147483646", "i64 4294967296")
    with pytest.raises(ValueError, match="out of u32 range"):
        adapt_buffer_rsrc_abi(overflow_ir, "i32")


def test_relax_barrier_vmcnt_positive_preserves_lgkmcnt():
    asm = """\
.LBB0_1:
\tglobal_load_dwordx4 v[0:3], v[40:41], off
\tglobal_load_dwordx4 v[10:13], v[42:43], off
\tglobal_load_dwordx4 v[14:17], v[44:45], off
\ts_waitcnt vmcnt(0) lgkmcnt(0)
\ts_barrier
\tds_write_b128 v46, v[0:3]
\ts_waitcnt lgkmcnt(0)
\tv_mmac_f32_16x16x32_fp8 v[20:23], v[0:1], v[2:3], v[20:23]
\ts_waitcnt vmcnt(0)
\tv_add_f32 v30, v10, v14
\ts_endpgm
"""
    out, relaxed = relax_readonly_barrier_vmcnt(asm)
    assert relaxed == 1
    assert "\ts_waitcnt vmcnt(2) lgkmcnt(0)\n" in out
    assert out.count("s_waitcnt vmcnt(0)") == 1


def test_relax_barrier_vmcnt_rejects_global_load_lds():
    asm = """\
.LBB0_1:
\tglobal_load_dwordx4 v[0:3], v[40:41], off
\tglobal_load_lds_dwordx4 v[42:43], off lds
\tglobal_load_dwordx4 v[10:13], v[44:45], off
\ts_waitcnt vmcnt(0)
\ts_barrier
\tv_add_f32 v20, v0, v1
\ts_waitcnt vmcnt(0)
\tv_add_f32 v30, v10, v11
\ts_endpgm
"""
    out, relaxed = relax_readonly_barrier_vmcnt(asm)
    assert relaxed == 0
    assert out == asm


def test_relax_barrier_vmcnt_rejects_store_atomic_and_cross_bb():
    asm_store = """\
.LBB0_1:
\tglobal_load_dwordx4 v[0:3], v[40:41], off
\tglobal_store_dword v[42:43], v0, off
\tglobal_load_dwordx4 v[10:13], v[44:45], off
\ts_waitcnt vmcnt(0)
\ts_barrier
\ts_waitcnt vmcnt(0)
\ts_endpgm
"""
    assert relax_readonly_barrier_vmcnt(asm_store) == (asm_store, 0)

    asm_post_store = """\
.LBB0_1:
\tglobal_load_dwordx4 v[0:3], v[40:41], off
\tglobal_load_dwordx4 v[10:13], v[44:45], off
\ts_waitcnt vmcnt(0)
\ts_barrier
\tglobal_store_dword v[42:43], v0, off
\ts_waitcnt vmcnt(0)
\ts_endpgm
"""
    assert relax_readonly_barrier_vmcnt(asm_post_store) == (asm_post_store, 0)

    asm_cross_bb = """\
.LBB0_1:
\tglobal_load_dwordx4 v[0:3], v[40:41], off
\tglobal_load_dwordx4 v[10:13], v[44:45], off
\ts_waitcnt vmcnt(0)
\ts_barrier
\ts_cbranch_scc0 .LBB0_2
.LBB0_2:
\ts_waitcnt vmcnt(0)
\ts_endpgm
"""
    assert relax_readonly_barrier_vmcnt(asm_cross_bb) == (asm_cross_bb, 0)


def test_relax_barrier_vmcnt_stops_at_first_touched_vreg():
    asm = """\
.LBB0_1:
\tglobal_load_dwordx4 v[0:3], v[40:41], off
\tglobal_load_dwordx4 v[10:13], v[42:43], off
\tglobal_load_dwordx4 v[14:17], v[44:45], off
\ts_waitcnt vmcnt(0)
\ts_barrier
\tv_mov_b32 v12, v0
\ts_waitcnt vmcnt(0)
\ts_endpgm
"""
    out, relaxed = relax_readonly_barrier_vmcnt(asm)
    assert relaxed == 1
    # v[14:17] is untouched (k=1), while v[10:13] overlaps v12 so FIFO stops there.
    assert "\ts_waitcnt vmcnt(1)\n" in out


def test_relax_barrier_vmcnt_ignores_dwarf_ltmp_labels():
    asm = """\
.LBB0_1:
\tglobal_load_dwordx4 v[0:3], v[40:41], off
\tglobal_load_dwordx4 v[10:13], v[42:43], off
.Ltmp130:
\t.loc 1 2680 51
\ts_waitcnt vmcnt(0) lgkmcnt(0)
\ts_barrier
\tds_write_b128 v46, v[0:3]
.Ltmp131:
\ts_waitcnt vmcnt(0)
\tv_add_f32 v30, v10, v11
\ts_endpgm
"""
    out, relaxed = relax_readonly_barrier_vmcnt(asm)
    assert relaxed == 1
    assert "\ts_waitcnt vmcnt(1) lgkmcnt(0)\n" in out


def test_probe_clang_buffer_rsrc_width_opt_and_fallback(tmp_path, monkeypatch):
    fake_clang = tmp_path / "clang-18"
    fake_clang.write_text("#!/bin/sh\n", encoding="utf-8")
    fake_opt = tmp_path / "opt"
    fake_opt.write_text("#!/bin/sh\n", encoding="utf-8")

    hcu_codegen_utils._probe_clang_buffer_rsrc_width_cached.cache_clear()

    class _Res:

        def __init__(self, rc, stderr=""):
            self.returncode = rc
            self.stderr = stderr

    calls = []

    def fake_run_i64(cmd, capture_output, text):
        calls.append(cmd)
        return _Res(0)

    monkeypatch.setattr(hcu_codegen_utils.subprocess, "run", fake_run_i64)
    assert hcu_codegen_utils.probe_clang_buffer_rsrc_width(fake_clang) == "i64"
    assert len(calls) == 1 and calls[0][0] == str(fake_opt.resolve())

    # Simulate legacy clang-18 where i64 fails verify and i32 succeeds (without opt).
    fake_opt.unlink()
    hcu_codegen_utils._probe_clang_buffer_rsrc_width_cached.cache_clear()
    calls.clear()

    def fake_run_i32(cmd, capture_output, text):
        calls.append(cmd)
        ll = [a for a in cmd if str(a).endswith(".ll")][0]
        if "probe_i64.ll" in ll:
            return _Res(1, "Intrinsic has incorrect argument type!")
        return _Res(0)

    monkeypatch.setattr(hcu_codegen_utils.subprocess, "run", fake_run_i32)
    assert hcu_codegen_utils.probe_clang_buffer_rsrc_width(fake_clang) == "i32"
    assert len(calls) == 2 and calls[0][0] == str(fake_clang.resolve())


def test_hip_options_validation_and_cache_hash_identity():
    try:
        from triton.backends.hcu.compiler_hcu import HIPOptions
    except Exception:
        pytest.skip("HCU Triton backend not installed in this environment")

    base = HIPOptions(arch="gfx938")
    assert base.allow_lds_cluster is False
    assert base.relax_readonly_barrier_vmcnt is False

    opt_cluster = HIPOptions(arch="gfx938", allow_lds_cluster=True)
    opt_relax = HIPOptions(arch="gfx938", relax_readonly_barrier_vmcnt=True)
    opt_both = HIPOptions(arch="gfx938", allow_lds_cluster=True, relax_readonly_barrier_vmcnt=True)
    hashes = {base.hash(), opt_cluster.hash(), opt_relax.hash(), opt_both.hash()}
    assert len(hashes) == 4

    with pytest.raises(ValueError, match="requires gfx938"):
        HIPOptions(arch="gfx936", allow_lds_cluster=True)
    with pytest.raises(ValueError, match="requires gfx938"):
        HIPOptions(arch="gfx936", relax_readonly_barrier_vmcnt=True)
    with pytest.raises(ValueError, match="must be a bool"):
        HIPOptions(arch="gfx938", allow_lds_cluster=1)
