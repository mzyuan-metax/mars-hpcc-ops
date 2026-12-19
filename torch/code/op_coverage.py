#!/usr/bin/env python3
"""op_coverage.py — Full aten op coverage test for pytorch-mars wheels.

Method (two tiers):
  T1 static: enumerate all registered ops via _dispatch_get_all_op_names();
     flag aten ops with a CUDA kernel via _dispatch_has_kernel_for_dispatch_key.
  T2 dynamic: for EVERY aten op, schema-driven synthetic inputs -> actually run
     on GPU. Classify: pass / unsupported (clean not-implemented family) /
     error (other runtime failure) / timeout / skip (inputs unconstructable).

v2: generic Optional[X]/List[X] type unwrapping (the pybind str(type) forms
are "Optional[Tensor]"/"List[int]", not legacy "Tensor?"/"int[]"); name
heuristics v2 (mask/condition->bool, length->int64, scale->1-D, dim1/dim2
distinct, boolean-out dtype, reduce->add, approximate->none); optional-None
fallback presets; per-record static CUDA-kernel flag.

Resume: JSONL append + poison list (segfault/hang recovery via marker file).
Usage: op_coverage.py <out.jsonl> <poison.txt>
Exit 0 = all ops processed; 43 = context-corrupt (wrapper poisons + resumes).
"""
import json
import os
import signal
import sys
import time

import torch

OUT = sys.argv[1]
POISON = sys.argv[2]
MARKER = OUT + ".marker"
# Optional "--only OP" mode: run exactly one op (for isolated retest with a
# fresh process per op -> clean CUDA context, correct crash attribution).
ONLY_OP = None
if "--only" in sys.argv:
    ONLY_OP = sys.argv[sys.argv.index("--only") + 1]
# Namespace scope: "all" (default, every torch.ops namespace) or "aten".
NS_SCOPE = os.environ.get("NS_SCOPE", "all")


class SkipOp(Exception):
    pass


class OpTimeout(Exception):
    pass


def _alarm(signum, frame):
    raise OpTimeout()


signal.signal(signal.SIGALRM, _alarm)

UNSUPPORTED_PAT = (
    "not implemented",
    "notimpl",
    "not supported",
    "unsupported",
    "could not run",
    "unknown backend",
    "no backend",
    "not available",
    "requires",  # e.g. "requires NCCL 2.29.7 or later" (clean degradation)
)

# CUDA context-corrupting errors (sticky: poisons every subsequent op).
CONTEXT_CORRUPT_PAT = (
    "illegal memory access",
    "unspecified launch failure",
    "misaligned address",
    "device-side assert triggered",
)


def is_context_corrupt(msg):
    m = msg.lower()
    return any(p in m for p in CONTEXT_CORRUPT_PAT)


def classify(exc):
    msg = str(exc).lower()
    for pat in UNSUPPORTED_PAT:
        if pat in msg:
            return "unsupported"
    return "error"


def parse_qname(q):
    ns, rest = q.split("::", 1)
    if "." in rest:
        base, ov = rest.rsplit(".", 1)
    else:
        base, ov = rest, None
    return ns, base, ov


def get_opload(q):
    ns, base, ov = parse_qname(q)
    try:
        nso = getattr(torch.ops, ns)
        pkt = getattr(nso, base)
        if ov:
            return getattr(pkt, ov)
        return pkt.default
    except Exception:
        return None


# Ops whose outputs are boolean -> out= tensors must be bool.
BOOLEAN_OPS = {
    "logical_and", "logical_or", "logical_xor", "logical_not",
    "eq", "ne", "gt", "ge", "lt", "le", "equal", "all", "any",
    "isfinite", "isinf", "isnan", "isposinf", "isneginf", "isreal",
    "is_nonzero", "is_leaf", "is_set_to", "is_same_size",
    "is_contiguous", "has_same_storage_numel", "has_compatible_shallow_copy_type",
    "is_inference", "is_signed", "is_floating_point",
    "allclose", "is_neg", "is_conj", "is_view",
    "_debug_has_internal_overlap",
}

# Ops whose outputs are int64 -> out= tensors must be long.
LONG_OPS = {
    "argmax", "argmin", "argsort", "_unique", "_unique2", "count_nonzero",
    "mode", "multilabel_margin_loss_forward",
}

INDEX_WORDS = ("index", "indices", "idx", "label", "target", "ids", "perm", "rank")
# Norm families whose weight/bias/running stats are C-shaped (1-D).
NORM_1D_WEIGHT = ("batch_norm", "group_norm", "instance_norm")
# Conv families: weight is OIHW-ish (4-D), bias C-shaped (1-D).
CONV_FAMILY = ("conv",)
# Op families whose inputs must be >=3D/4D (try those presets first).
PREF_4D3D = (
    "attention", "batch_norm", "group_norm", "instance_norm",
    "adaptive_avg_pool", "max_pool", "avg_pool", "conv",
    "interpolate", "upsample", "grid_sampler", "ctc_loss",
)
INT_DEFAULTS = {
    "dim": 0,
    "dim0": 0,
    "dim1": 0,  # diagonal/diag_embed pair with dim2=1 (must differ)
    "dim2": 1,
    "dim3": 2,
    "groups": 1,
    "size": 3,
    "kernel_size": 1,
    "stride": 1,
    "padding": 0,
    "dilation": 1,
    "num_batches": 2,
    "steps": 2,
    "repeats": 2,
    "axis": 0,
    "diagonal": 0,
    "offset": 0,
}


def tensor_for(op_base, name, is_out, preset):
    # presets: 0 -> (3,3), 1 -> (3,), 2 -> (), 3 -> (2,3,3), 4 -> (2,3,3,3)
    low = name.lower()
    shape = ((3, 3), (3,), (), (2, 3, 3), (2, 3, 3, 3))[preset]
    if low == "grid":
        return torch.randn(2, 3, 3, 2, device="cuda")
    if any(f in op_base for f in NORM_1D_WEIGHT) and low in (
        "weight", "bias", "running_mean", "running_var",
    ):
        return torch.randn(3, device="cuda")
    if any(f in op_base for f in CONV_FAMILY):
        if low == "weight":
            return torch.randn(3, 3, 3, 3, device="cuda")
        if low == "bias":
            return torch.randn(3, device="cuda")
    if any(w in low for w in INDEX_WORDS):
        if preset == 2:
            return torch.tensor([0], dtype=torch.int64, device="cuda")
        return torch.tensor([0, 1, 2], dtype=torch.int64, device="cuda")
    if "mask" in low or "condition" in low or low == "cond":
        return torch.ones(shape, dtype=torch.bool, device="cuda")
    if "length" in low:
        return torch.ones(1 if preset == 2 else 3, dtype=torch.int64, device="cuda")
    if low == "scale":
        return torch.ones(3, device="cuda", dtype=torch.float32)  # 1-D per-channel
    if is_out and op_base in BOOLEAN_OPS:
        return torch.empty(shape, dtype=torch.bool, device="cuda")
    if is_out and op_base in LONG_OPS:
        return torch.empty(shape, dtype=torch.int64, device="cuda")
    return torch.randn(shape, device="cuda", dtype=torch.float32)


def int_for(name):
    low = name.lower()
    # exact match first (prefix loop would map dim2 -> 0 via "dim")
    for k, v in INT_DEFAULTS.items():
        if low == k:
            return v
    for k, v in INT_DEFAULTS.items():
        if low == k or low.startswith(k + "_") or low.startswith(k):
            return v
    if low.startswith("dim"):
        return 0
    return 2


def _strip_optional(t):
    """'Optional[X]' / 'X?' -> (inner, optional)."""
    if t.startswith("Optional[") and t.endswith("]"):
        return t[len("Optional["):-1], True
    if t.endswith("?"):
        return t[:-1], True
    return t, False


def _scalar_for(base, name):
    """Value for a non-tensor base type; raises SkipOp if unconstructable."""
    low = name.lower()
    if base in ("float", "double", "number"):
        return 1.0
    if base in ("int", "SymInt"):
        return int_for(name)
    if base == "bool":
        return False if low in ("train", "pin_memory", "non_blocking") else True
    if base in ("ScalarType", "Dtype"):
        return torch.float32
    if base == "Scalar":
        return 1.0
    if base == "Device":
        return torch.device("cuda", 0)
    if base == "MemoryFormat":
        return torch.contiguous_format
    if base == "Layout":
        return torch.strided
    if base == "Generator":
        return None
    if base == "str":
        if low == "reduce":
            return "add"
        if low in ("reduction", "approximate"):
            return "none"
        return "x"
    raise SkipOp("type:" + base)


def build_args(schema_args, op_base, preset, opt_none=False, list_len=2):
    kwargs = {}
    pos_names = []
    kw_names = []
    for a in schema_args:
        t = str(a.type)  # pybind str: "Tensor"/"Optional[Tensor]"/"List[int]"/...
        n = a.name
        if a.is_out or a.kwarg_only:
            kw_names.append(n)
        else:
            pos_names.append(n)
        inner, optional = _strip_optional(t)
        if optional and opt_none:
            kwargs[n] = None  # try "argument omitted" semantics
            continue
        # List forms: List[X] / X[] / SymInt[]
        list_base = None
        if inner.startswith("List[") and inner.endswith("]"):
            list_base = inner[5:-1]
        elif inner.endswith("[]"):
            list_base = inner[:-2]
        if list_base is not None:
            li, _lopt = _strip_optional(list_base)
            if li == "Tensor":
                kwargs[n] = [
                    tensor_for(op_base, n, False, preset),
                    tensor_for(op_base, n, False, preset),
                ]
            elif li in ("int", "SymInt"):
                if "dim" in n.lower():
                    kwargs[n] = [0, 1]
                else:
                    kwargs[n] = [3] * list_len
            elif li in ("float", "double", "number"):
                if "scale" in n.lower():
                    kwargs[n] = [1.0] * list_len
                else:
                    kwargs[n] = [1.0, 1.0]
            elif li == "bool":
                kwargs[n] = [True, True]
            else:
                raise SkipOp("type:" + t)
            continue
        if inner == "Tensor":
            kwargs[n] = tensor_for(op_base, n, a.is_out, preset)
        elif inner == "Storage":
            try:
                kwargs[n] = torch.empty(3, device="cuda").untyped_storage()
            except Exception:
                raise SkipOp("type:" + t)
        else:
            kwargs[n] = _scalar_for(inner, n)
    return kwargs, pos_names, kw_names


# (preset, opt_none, list_len) attempts in order; "none" mode passes None for
# all Optional args; list_len varies fixed-size List[int] arity (2/3/4 —
# backward ops want 3- or 4-element arrays).
PRESET_SEQ = (
    (0, False, 2), (1, False, 2), (2, False, 2), (3, False, 2), (4, False, 2),
    (0, True, 2), (1, True, 2),
    (0, False, 3), (1, False, 3),
    (0, False, 4),
)


def run_one(q):
    ol = get_opload(q)
    if ol is None:
        return "skip", "no-opload"
    _, op_base, _ = parse_qname(q)
    schema = ol._schema
    last = None
    seq = PRESET_SEQ
    if any(f in op_base for f in PREF_4D3D):
        front = [p for p in PRESET_SEQ if p[0] in (3, 4)]
        back = [p for p in PRESET_SEQ if p[0] not in (3, 4)]
        seq = tuple(front + back)
    for preset, opt_none, list_len in seq:
        try:
            kwargs, pos_names, kw_names = build_args(
                schema.arguments, op_base, preset, opt_none, list_len
            )
        except SkipOp as e:
            return "skip", str(e)
        except Exception as e:  # arg construction oddity
            if is_context_corrupt(str(e)):
                return "context-corrupt", str(e).split("\n")[0][:160]
            last = ("error", str(e)[:160])
            continue
        try:
            signal.alarm(10)
            try:
                with torch.no_grad():
                    try:
                        # positional for regular args (avoids torch-2.0-style
                        # 'self' keyword collision with OpOverload.__call__),
                        # keyword for out=/kwarg-only args.
                        out = ol(
                            *[kwargs[n] for n in pos_names],
                            **{n: kwargs[n] for n in kw_names},
                        )
                    except TypeError as ke:
                        if "positional argument" in str(ke) or "unexpected keyword" in str(ke):
                            out = ol(*[kwargs[n] for n in pos_names + kw_names])
                        else:
                            raise
                    # per-op sync: surface async kernel errors (OOB etc.) on
                    # the culprit op itself, so context corruption is
                    # attributed correctly (poison culprit, not the next op).
                    torch.cuda.synchronize()
                signal.alarm(0)
            except OpTimeout:
                signal.alarm(0)
                last = ("timeout", "alarm-10s")
                continue
            # consume result (force lazy errors)
            if isinstance(out, torch.Tensor):
                _ = out.data_ptr()
            return "pass", ""
        except Exception as e:
            signal.alarm(0)
            msg = str(e).split("\n")[0][:160]
            if is_context_corrupt(str(e)):
                return "context-corrupt", msg
            cls = classify(e)
            if cls == "unsupported":
                return "unsupported", msg
            last = (cls, msg)
            # try next preset for shape/dtype-ish errors
    if last:
        return last
    return "skip", "no-preset"


def main():
    done = set()
    if os.path.exists(OUT):
        with open(OUT) as f:
            for line in f:
                try:
                    done.add(json.loads(line)["op"])
                except Exception:
                    pass
    poison = set()
    if os.path.exists(POISON):
        with open(POISON) as f:
            poison = {l.strip() for l in f if l.strip()}

    from torch._C import _dispatch_get_all_op_names, _dispatch_has_kernel_for_dispatch_key

    all_ops = sorted(_dispatch_get_all_op_names())
    if ONLY_OP:
        ops = [ONLY_OP]
    elif NS_SCOPE == "aten":
        ops = [o for o in all_ops if o.startswith("aten::")]
    else:
        ops = all_ops
    # warm up CUDA context
    torch.ones(1, device="cuda")

    fout = open(OUT, "a")
    n_pass = n_unsup = n_err = n_skip = n_to = n_done = 0
    for q in ops:
        if q in done or q in poison:
            n_done += 1
            continue
        with open(MARKER, "w") as mf:
            mf.write(q)
        cuda_flag = bool(_dispatch_has_kernel_for_dispatch_key(q, "CUDA"))
        t0 = time.time()
        try:
            status, msg = run_one(q)
        except Exception as e:  # unexpected harness error
            status, msg = "error", "harness:" + str(e)[:120]
        if status == "context-corrupt":
            # sticky CUDA context error: record nothing, exit; the wrapper
            # poisons the marker op (this one) and resumes from the next op.
            fout.flush()
            print(f"CONTEXT-CORRUPT at {q}: {msg}", flush=True)
            os._exit(43)
        dt = int((time.time() - t0) * 1000)
        rec = {"op": q, "status": status, "err": msg, "ms": dt, "cuda": cuda_flag}
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        if status == "pass":
            n_pass += 1
        elif status == "unsupported":
            n_unsup += 1
        elif status == "timeout":
            n_to += 1
        elif status == "skip":
            n_skip += 1
        else:
            n_err += 1
        total_seen = n_pass + n_unsup + n_err + n_skip + n_to + n_done
        if total_seen % 200 == 0:
            print(f"progress {total_seen}/{len(ops)}", flush=True)
    fout.close()

    # static CUDA-kernel flags (cheap, no execution): all-namespace scope plus
    # the aten subset, so the report can headline "all torch.ops" while still
    # breaking out the aten operator library.
    aten_ops = [o for o in all_ops if o.startswith("aten::")]
    ops_cuda = sum(1 for o in ops if _dispatch_has_kernel_for_dispatch_key(o, "CUDA"))
    aten_cuda = sum(1 for o in aten_ops if _dispatch_has_kernel_for_dispatch_key(o, "CUDA"))
    summary = {
        "ops_total": len(ops),
        "ops_cuda_kernel": ops_cuda,
        "aten_total": len(aten_ops),
        "aten_cuda_kernel": aten_cuda,
        "pass": n_pass,
        "unsupported": n_unsup,
        "error": n_err,
        "timeout": n_to,
        "skip": n_skip,
        "resumed_done": n_done,
    }
    with open(OUT + ".summary", "w") as f:
        json.dump(summary, f)
    print("SUMMARY " + json.dumps(summary), flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
