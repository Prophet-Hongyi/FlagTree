# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""Pure-Python HCU codegen helpers for DTK clang ABI probing and gfx938 barrier vmcnt relaxation."""

import functools
from pathlib import Path
import re
import subprocess
import tempfile
from typing import Optional, Tuple

_MAKE_BUFFER_RSRC_TOKEN = "@llvm.amdgcn.make.buffer.rsrc."
_VGPR_RANGE_RE = re.compile(r"\bv\[(\d+):(\d+)\]")
_VGPR_SINGLE_RE = re.compile(r"\bv(\d+)\b")
_VGPR_DEST_RE = re.compile(r"^v(?:\d+|\[\d+:\d+\])$")
_BB_LABEL_RE = re.compile(r"^(?:\.LBB[0-9_]+|[A-Za-z_][A-Za-z0-9_.$]*):\s*(?:;.*)?$")
_ANY_LABEL_RE = re.compile(r"^[^\s;]+:\s*(?:;.*)?$")
_BB_TERMINATOR_RE = re.compile(r"^s_(?:cbranch|branch|setpc|swappc|call|endpgm|trap|rfe)")
_VMCNT_RE = re.compile(r"\bvmcnt\((\d+)\)")
_IMPURE_MEM_PREFIXES = (
    "global_store",
    "global_atomic",
    "flat_",
    "buffer_",
    "scratch_",
    "ds_gws_",
    "s_sendmsg",
)


def _find_matching_paren(text: str, open_idx: int) -> int:
    depth = 0
    for idx in range(open_idx, len(text)):
        ch = text[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return idx
    return -1


def _split_top_level_args(arg_str: str):
    parts = []
    buf = []
    depth = 0
    for ch in arg_str:
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            parts.append("".join(buf).strip())
            buf = []
            continue
        buf.append(ch)
    if buf:
        parts.append("".join(buf).strip())
    return parts


def _build_buffer_rsrc_probe_ir(num_records_ty: str) -> str:
    return ('target triple = "amdgcn-amd-amdhsa"\n'
            f"declare ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1("
            f"ptr addrspace(1) readnone, i16, {num_records_ty}, i32)\n"
            "declare i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8), i32, i32, i32 immarg)\n"
            "define amdgpu_kernel void @__hcu_rsrc_abi_probe(ptr addrspace(1) %p, ptr addrspace(1) %out) {\n"
            f"  %r = call ptr addrspace(8) @llvm.amdgcn.make.buffer.rsrc.p8.p1("
            f"ptr addrspace(1) %p, i16 0, {num_records_ty} 64, i32 159744)\n"
            "  %v = call i32 @llvm.amdgcn.raw.ptr.buffer.load.i32(ptr addrspace(8) %r, i32 0, i32 0, i32 0)\n"
            "  store i32 %v, ptr addrspace(1) %out\n"
            "  ret void\n"
            "}\n")


@functools.lru_cache(maxsize=16)
def _probe_clang_buffer_rsrc_width_cached(
    clang_path_str: str,
    file_identity: Tuple[int, int, int, int],
    target_triple: str,
    arch: str,
) -> Optional[str]:
    del file_identity  # Cache key only.
    clang_path = Path(clang_path_str)
    opt_path = clang_path.parent / "opt"
    with tempfile.TemporaryDirectory(prefix="hcu-rsrc-abi-probe-") as tmp:
        tmp_dir = Path(tmp)
        for width in ("i64", "i32"):
            ll_file = tmp_dir / f"probe_{width}.ll"
            ll_file.write_text(_build_buffer_rsrc_probe_ir(width), encoding="utf-8")
            if opt_path.is_file():
                cmd = [str(opt_path), "-passes=verify", "-disable-output", str(ll_file)]
            else:
                s_file = tmp_dir / f"probe_{width}.s"
                cmd = [
                    str(clang_path),
                    "-target",
                    target_triple,
                    f"-mcpu={arch}:xnack-",
                    "-O3",
                    "-S",
                    "-x",
                    "ir",
                    str(ll_file),
                    "-o",
                    str(s_file),
                ]
            res = subprocess.run(cmd, capture_output=True, text=True)
            if res.returncode == 0 and "Intrinsic has incorrect argument type" not in res.stderr:
                return width
    return None


def probe_clang_buffer_rsrc_width(
    clang_path: Path,
    target_triple: str = "amdgcn-amd-amdhsa",
    arch: str = "gfx938",
) -> Optional[str]:
    """Probe whether the active DTK clang/opt expects i64 or i32 for make.buffer.rsrc num_records."""
    resolved = Path(clang_path).resolve()
    info = resolved.stat()
    identity = (info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns)
    return _probe_clang_buffer_rsrc_width_cached(str(resolved), identity, target_triple, arch)


def adapt_buffer_rsrc_abi(ir_text: str, target_width: Optional[str]) -> Tuple[str, int]:
    """Adapt llvm.amdgcn.make.buffer.rsrc.* num_records between i32 and i64 when needed.

    - Returns `(ir_text, 0)` untouched when `target_width` is None/unknown or the IR
      already matches `target_width`.
    - Widening `i32 -> i64` zero-extends SSA values or constants.
    - Narrowing `i64 -> i32` only permits constant values proved within `[0, 2^32 - 1]`,
      raising `ValueError` otherwise rather than silently truncating high bits.
    """
    if target_width not in ("i32", "i64") or _MAKE_BUFFER_RSRC_TOKEN not in ir_text:
        return ir_text, 0

    src_width = "i32" if target_width == "i64" else "i64"
    src_prefix_re = re.compile(rf"^{src_width}\b")

    out_lines = []
    adapted_calls = 0
    adapted_decls = 0
    zext_id = 0

    for line in ir_text.splitlines():
        pos = line.find(_MAKE_BUFFER_RSRC_TOKEN)
        if pos != -1:
            open_idx = line.find("(", pos)
            close_idx = _find_matching_paren(line, open_idx) if open_idx != -1 else -1
            if open_idx != -1 and close_idx != -1:
                args = _split_top_level_args(line[open_idx + 1:close_idx])
                if len(args) == 4 and src_prefix_re.match(args[2]):
                    stripped = line.lstrip()
                    if stripped.startswith("declare"):
                        args[2] = src_prefix_re.sub(target_width, args[2], count=1)
                        out_lines.append(line[:open_idx + 1] + ", ".join(args) + line[close_idx:])
                        adapted_decls += 1
                        continue
                    if "call" in line[:pos]:
                        indent = line[:len(line) - len(stripped)]
                        parts = args[2].split()
                        val = parts[-1]
                        attrs = " ".join(parts[1:-1])
                        attr_pfx = (attrs + " ") if attrs else ""
                        if target_width == "i64":
                            if val.startswith("%"):
                                zname = f"%__hcu_buf_nrec64_{zext_id}"
                                zext_id += 1
                                out_lines.append(f"{indent}{zname} = zext i32 {val} to i64")
                                args[2] = f"i64 {attr_pfx}{zname}"
                            else:
                                ival = int(val) & 0xFFFFFFFF
                                args[2] = f"i64 {attr_pfx}{ival}"
                        else:
                            if val.startswith("%"):
                                raise ValueError(
                                    f"Cannot safely narrow dynamic i64 buffer.rsrc num_records ({val}) to i32")
                            ival = int(val)
                            if ival < 0 or ival > 0xFFFFFFFF:
                                raise ValueError(f"buffer.rsrc num_records out of u32 range: {ival}")
                            args[2] = f"i32 {attr_pfx}{ival}"
                        out_lines.append(line[:open_idx + 1] + ", ".join(args) + line[close_idx:])
                        adapted_calls += 1
                        continue
        out_lines.append(line)

    if adapted_decls == 0 and adapted_calls == 0:
        return ir_text, 0
    trailing = "\n" if ir_text.endswith("\n") else ""
    return "\n".join(out_lines) + trailing, adapted_calls


def _parse_vregs(text: str):
    regs = set()
    for match in _VGPR_RANGE_RE.finditer(text):
        regs.update(range(int(match.group(1)), int(match.group(2)) + 1))
    for match in _VGPR_SINGLE_RE.finditer(text):
        regs.add(int(match.group(1)))
    return regs


def _is_pure_vgpr_global_load(op: str, operands_str: str) -> bool:
    """Return True only for pure global->VGPR loads (strictly excluding global_load_lds)."""
    if not op.startswith("global_load_"):
        return False
    if "_lds" in op or op.startswith("global_load_lds"):
        return False
    tokens = [tok.strip() for tok in operands_str.split(",")]
    if not tokens or not _VGPR_DEST_RE.match(tokens[0]):
        return False
    if any(tok == "lds" for tok in tokens[1:]):
        return False
    return True


def relax_readonly_barrier_vmcnt(assembly: str) -> Tuple[str, int]:
    """Provably sound single-BB relaxation of `s_waitcnt vmcnt(0)` before `s_barrier`.

    Opt-in contract: the caller asserts that read-only global loads kept in flight
    across `s_barrier` do not alias any global store issued by another wave in the
    same CTA before the subsequent `vmcnt(0)` wait (for example read-only weight
    panels in persistent GEMM/MoE kernels).

    Soundness invariants enforced per basic block:
    1. Every in-flight VMEM op since the previous `vmcnt(0)` wait must be a pure
       VGPR-destination `global_load_*` (explicitly excluding `global_load_lds*`,
       all stores, atomics, flat/buffer/scratch ops, and GWS/sendmsg ops).
    2. After `s_waitcnt vmcnt(0)` + `s_barrier`, there must exist a later `vmcnt(0)`
       wait in the same basic block with no intervening stores/atomics/direct-to-LDS
       loads, no partial `vmcnt(N>0)` waits, and no control-flow transfers.
    3. Only the trailing `k` loads (`1 <= k <= 15`) whose destination VGPRs are
       completely disjoint from every VGPR read or written between the two waits
       remain un-drained across `s_barrier`, rewriting `vmcnt(0)` -> `vmcnt(k)`
       while preserving any sibling `lgkmcnt(...)` / `expcnt(...)` counters.
    """
    lines = assembly.splitlines(keepends=True)
    bb_ranges = []
    cur_start = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if _BB_LABEL_RE.match(stripped):
            bb_ranges.append((cur_start, idx))
            cur_start = idx
        elif _BB_TERMINATOR_RE.match(stripped):
            bb_ranges.append((cur_start, idx + 1))
            cur_start = idx + 1
    bb_ranges.append((cur_start, len(lines)))

    relaxed = 0
    for b0, b1 in bb_ranges:
        fifo = []
        impure = False
        cand_sites = []
        for idx in range(b0, b1):
            stripped = lines[idx].strip()
            if not stripped or stripped.startswith((";", ".")) or _ANY_LABEL_RE.match(stripped):
                continue
            code = stripped.split(";", 1)[0].strip()
            if not code:
                continue
            parts = code.split(None, 1)
            op = parts[0]
            operands = parts[1] if len(parts) > 1 else ""
            if _is_pure_vgpr_global_load(op, operands):
                first_op = operands.split(",", 1)[0].strip()
                fifo.append((idx, _parse_vregs(first_op)))
            elif op.startswith("global_load_") or op.startswith(_IMPURE_MEM_PREFIXES):
                # Reject global_load_lds*, malformed global_load_*, stores, atomics, flat/buffer/scratch.
                impure = True
                fifo.clear()
            elif op == "s_waitcnt":
                match = _VMCNT_RE.search(code)
                if match:
                    val = int(match.group(1))
                    if val == 0:
                        j = idx + 1
                        while j < b1:
                            nxt = lines[j].strip()
                            if not nxt or nxt.startswith((";", ".")):
                                j += 1
                                continue
                            break
                        if j < b1 and lines[j].strip().split(";", 1)[0].strip() == "s_barrier":
                            if not impure and len(fifo) >= 2:
                                cand_sites.append((idx, list(fifo)))
                        fifo.clear()
                        impure = False
                    elif val < len(fifo):
                        fifo = fifo[-val:]

        for wait_idx, snap in cand_sites:
            next_wait = None
            aborted = False
            for idx in range(wait_idx + 1, b1):
                stripped = lines[idx].strip()
                if not stripped or stripped.startswith((";", ".")) or _ANY_LABEL_RE.match(stripped):
                    continue
                code = stripped.split(";", 1)[0].strip()
                if not code:
                    continue
                parts = code.split(None, 1)
                op = parts[0]
                operands = parts[1] if len(parts) > 1 else ""
                if _is_pure_vgpr_global_load(op, operands):
                    continue
                if op.startswith("global_load_") or op.startswith(_IMPURE_MEM_PREFIXES):
                    aborted = True
                    break
                if op == "s_waitcnt":
                    match = _VMCNT_RE.search(code)
                    if match:
                        if int(match.group(1)) == 0:
                            next_wait = idx
                            break
                        aborted = True
                        break
            if aborted or next_wait is None:
                continue

            used = set()
            for idx in range(wait_idx + 1, next_wait):
                stripped = lines[idx].strip()
                if not stripped or stripped.startswith((";", ".")) or _ANY_LABEL_RE.match(stripped):
                    continue
                code = stripped.split(";", 1)[0].strip()
                if code:
                    used |= _parse_vregs(code)

            k = 0
            for _load_idx, dst in reversed(snap):
                if dst and dst.isdisjoint(used):
                    k += 1
                else:
                    break
            if 0 < k <= 15:
                lines[wait_idx] = _VMCNT_RE.sub(f"vmcnt({k})", lines[wait_idx], count=1)
                relaxed += 1

    return "".join(lines), relaxed
