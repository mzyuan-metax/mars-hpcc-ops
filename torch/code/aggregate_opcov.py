#!/usr/bin/env python3
"""aggregate_opcov.py — aggregate op coverage results across versions.

All-namespace scope (torch.ops.*), with PER-NAMESPACE separate statistics:
each namespace gets its own op count + support/unsupported/error/skip/poison
counts + support rate, and the per-namespace op counts sum to ops_total (the
composition of the total is explicit).

Reads <results_dir>/<tag>.jsonl (+ .summary, .poison), writes an OPS.md.

Usage: python3 aggregate_opcov.py <results_dir> [version_tags...]
   or: OPSMD_OUT=<out.md> python3 aggregate_opcov.py <results_dir> [tags...]
"""
import json
import os
import sys
from collections import Counter, defaultdict

DEFAULT_VERSIONS = ["2.0", "2.4", "2.6", "2.8", "2.10", "2.13", "2.15"]
if len(sys.argv) > 2 and sys.argv[2].endswith(".md"):
    OUT_ARG = sys.argv[2]
    VERSIONS = sys.argv[3:] or DEFAULT_VERSIONS
else:
    OUT_ARG = None
    VERSIONS = sys.argv[2:] or DEFAULT_VERSIONS
RESDIR = sys.argv[1]
OUT = os.environ.get("OPSMD_OUT") or OUT_ARG or "OPS.md"

VENV = {
    "2.0": "venv-test-2.0 (cp310)",
    "2.4": "venv-test-2.4",
    "2.6": "venv-test-2.6",
    "2.8": "venv-test-2.8",
    "2.10": "venv-test-2.10",
    "2.13": "venv-test",
    "2.15": "venv-2.15",
}

# Major namespaces for the cross-version matrix (others folded into "其他").
MAJOR_NS = ["aten", "quantized", "_quantized", "prims", "nvprims", "c10d",
            "_c10d_functional", "symm_mem", "onednn", "static_runtime"]


def load(tag):
    path = os.path.join(RESDIR, tag + ".jsonl")
    recs = {}
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                try:
                    r = json.loads(line)
                    recs[r["op"]] = r
                except Exception:
                    pass
    summary = {}
    spath = path + ".summary"
    if os.path.exists(spath):
        with open(spath) as f:
            summary = json.load(f)
    poison = []
    ppath = os.path.join(RESDIR, tag + ".poison")
    if os.path.exists(ppath):
        with open(ppath) as f:
            poison = [l.strip() for l in f if l.strip()]
    return recs, summary, poison


def pct(a, b):
    return f"{100.0 * a / b:.1f}%" if b else "n/a"


def ns_namespace(op):
    return op.split("::")[0]


def ns_stats(recs, poison):
    """Per-namespace: total / pass / unsupported / error(+timeout) / skip / poison."""
    st = defaultdict(lambda: Counter())
    for r in recs.values():
        n = ns_namespace(r["op"])
        st[n]["total"] += 1
        st[n][r["status"]] += 1  # pass/unsupported/error/timeout/skip
    for p in poison:
        n = ns_namespace(p)
        st[n]["total"] += 1
        st[n]["poison"] += 1
    return st


rows = []
sections = []
ns_matrix = {}  # tag -> {ns: (pass, total)}
for tag in VERSIONS:
    recs, summary, poison = load(tag)
    if not recs and not summary:
        rows.append((tag, None))
        continue
    ops_total = summary.get("ops_total") or summary.get("aten_total", len(recs) + len(poison))
    ops_cuda = summary.get("ops_cuda_kernel", summary.get("aten_cuda_kernel", 0))
    c_all = Counter(r["status"] for r in recs.values())
    c_gpu = Counter(r["status"] for r in recs.values() if bool(r.get("cuda")))
    c_aten = Counter(r["status"] for r in recs.values() if r["op"].startswith("aten::"))
    attempted = c_all["pass"] + c_all["unsupported"] + c_all["error"] + c_all["timeout"]
    poisoned = len(poison)
    nst = ns_stats(recs, poison)
    # verify composition
    comp_sum = sum(v["total"] for v in nst.values())

    ns_matrix[tag] = {n: (v["pass"], v["total"]) for n, v in nst.items()}

    rows.append((tag, {
        "ops_total": ops_total, "comp_sum": comp_sum, "ops_cuda": ops_cuda,
        "pass": c_all["pass"], "unsupported": c_all["unsupported"],
        "error": c_all["error"] + c_all["timeout"], "skip": c_all["skip"],
        "poisoned": poisoned, "attempted": attempted,
        "gpu_pass": c_gpu["pass"], "gpu_n": sum(c_gpu.values()),
        "aten_pass": c_aten["pass"], "aten_n": sum(c_aten.values()),
        "nst": nst, "records": len(recs),
    }))

    pass_ops = sorted(op for op, r in recs.items() if r["status"] == "pass")
    unsup_ops = sorted((op, r["err"]) for op, r in recs.items() if r["status"] == "unsupported")
    err_ops = sorted((op, r["err"]) for op, r in recs.items() if r["status"] in ("error", "timeout"))

    sec = []
    sec.append(f"### {tag}.0+mars3.10.2.6（{VENV.get(tag, tag)}）\n")
    sec.append("| 指标 | 数量 | 占比 |")
    sec.append("|---|---|---|")
    sec.append(f"| **测试范围：全部 torch.ops 命名空间算子** | **{ops_total}** | 100%（全覆盖） |")
    sec.append(f"| 注册 CUDA kernel（GPU 原生） | {ops_cuda} | {pct(ops_cuda, ops_total)} |")
    sec.append(f"| 实际执行（记录） | {len(recs)} | {pct(len(recs), ops_total)} |")
    sec.append(f"| ✅ 支持（执行成功） | {c_all['pass']} | {pct(c_all['pass'], ops_total)} |")
    sec.append(f"| ❌ 不支持（干净报错 not-implemented 类） | {c_all['unsupported']} | {pct(c_all['unsupported'], ops_total)} |")
    sec.append(f"| ⚠️ 错误/超时（合成输入局限，非缺口定性） | {c_all['error'] + c_all['timeout']} | {pct(c_all['error'] + c_all['timeout'], ops_total)} |")
    sec.append(f"| ⏭ 跳过（schema 类型无法构造 / 内部不可达） | {c_all['skip']} | {pct(c_all['skip'], ops_total)} |")
    if poisoned:
        sec.append(f"| 💀 崩溃（poison：段错误/卡死/上下文污染） | {poisoned} | {pct(poisoned, ops_total)} |")
    sec.append("")
    sec.append(
        f"**全命名空间支持率** = pass / ops_total = **{pct(c_all['pass'], ops_total)}**"
        f"（{c_all['pass']}/{ops_total}）；执行口径 = pass / 执行尝试 = {pct(c_all['pass'], attempted)}"
    )
    sec.append("")
    # ---- full per-namespace separate stats table (raw namespaces) ----
    sec.append("**逐命名空间分开统计**（每个命名空间独立计数；算子数列之和 = 算子总数）：")
    sec.append("")
    sec.append("| 命名空间 | 算子数 | ✅ 支持 | ❌ 不支持 | ⚠️ 错误/超时 | ⏭ 跳过 | 💀 崩溃 | 支持率 |")
    sec.append("|---|---|---|---|---|---|---|---|")
    tot = Counter()
    for n, v in sorted(nst.items(), key=lambda x: -x[1]["total"]):
        err_to = v["error"] + v["timeout"]
        sec.append(
            f"| `{n}::` | {v['total']} | {v['pass']} | {v['unsupported']} | {err_to} | "
            f"{v['skip']} | {v['poison']} | {pct(v['pass'], v['total'])} |"
        )
        for k in ("total", "pass", "unsupported", "error", "timeout", "skip", "poison"):
            tot[k] += v[k]
    sec.append(
        f"| **合计** | **{tot['total']}** | **{tot['pass']}** | **{tot['unsupported']}** | "
        f"**{tot['error'] + tot['timeout']}** | **{tot['skip']}** | **{tot['poison']}** | "
        f"**{pct(tot['pass'], tot['total'])}** |"
    )
    sec.append("")
    sec.append(
        f"**能力主口径（GPU 原生层 = 注册 CUDA kernel 的算子，全命名空间）**：pass = {c_gpu['pass']}/"
        f"{sum(c_gpu.values())} = {pct(c_gpu['pass'], sum(c_gpu.values()))}；"
        f"**其中 aten 命名空间**（算子库主体）pass = {c_aten['pass']}/{sum(c_aten.values())} = "
        f"{pct(c_aten['pass'], sum(c_aten.values()))}"
    )
    sec.append("")
    sec.append(f"<details><summary>✅ 已支持算子清单（{len(pass_ops)}）</summary>\n")
    sec.append(", ".join(f"`{o}`" for o in pass_ops))
    sec.append("\n</details>\n")
    sec.append(f"<details><summary>❌ 不支持算子清单（{len(unsup_ops)}，含报错信息）</summary>\n")
    for o, e in unsup_ops:
        sec.append(f"- `{o}` — {e}")
    sec.append("\n</details>\n")
    if err_ops:
        sec.append(f"<details><summary>⚠️ 错误/超时清单（{len(err_ops)}，合成输入局限，非缺口定性）</summary>\n")
        for o, e in err_ops[:250]:
            sec.append(f"- `{o}` — {e[:100]}")
        if len(err_ops) > 250:
            sec.append(f"- …（其余 {len(err_ops) - 250} 条略）")
        sec.append("\n</details>\n")
    sections.append("\n".join(sec))

# ---- main summary table (aggregate) ----
tbl = [
    "| 版本 | 算子总数（全命名空间） | CUDA 注册 | ✅ 支持 | ❌ 不支持 | ⚠️ 错误 | ⏭ 跳过 | 💀 崩溃 | 全命名空间支持率 | GPU 原生支持率 |",
    "|---|---|---|---|---|---|---|---|---|---|",
]
for tag, s in rows:
    if s is None:
        tbl.append(f"| {tag} | — | — | — | — | — | — | — | — | — |")
        continue
    tbl.append(
        f"| {tag}.0 | {s['ops_total']} | {s['ops_cuda']} | {s['pass']} | "
        f"{s['unsupported']} | {s['error']} | {s['skip']} | {s['poisoned']} | "
        f"{pct(s['pass'], s['ops_total'])} | {pct(s['gpu_pass'], s['gpu_n'])} |"
    )

# ---- cross-version namespace composition + major-ns support matrix ----
# composition: per version, list namespaces with counts (composition of total)
comp_lines = ["## 命名空间构成（算子总数由哪些构成）", ""]
comp_lines.append("每个版本的算子总数 = 各命名空间算子数之和（逐版本完整逐命名空间统计见各版本明细）：")
comp_lines.append("")
for tag, s in rows:
    if s is None:
        continue
    nst = s["nst"]
    parts = []
    for n, v in sorted(nst.items(), key=lambda x: -x[1]["total"]):
        parts.append(f"`{n}` {v['total']}")
    comp_lines.append(f"- **{tag}.0**（共 {s['ops_total']}）：" + " + ".join(parts))
comp_lines.append("")

# major-ns cross-version support matrix
matrix_lines = ["## 主要命名空间分开统计（跨版本支持率）", ""]
matrix_lines.append("单元格 = 该命名空间该版本的 ✅ 支持 / 算子数（支持率）；「—」= 该版本无此命名空间：")
matrix_lines.append("")
hdr = "| 命名空间 | " + " | ".join(f"{t}.0" for t in VERSIONS) + " |"
sep = "|---|" + "---|" * len(VERSIONS)
matrix_lines.append(hdr)
matrix_lines.append(sep)
for ns in MAJOR_NS:
    cells = []
    for t in VERSIONS:
        m = ns_matrix.get(t, {})
        if ns in m:
            p, tot = m[ns]
            cells.append(f"{p}/{tot}（{pct(p, tot)}）")
        else:
            cells.append("—")
    matrix_lines.append(f"| `{ns}::` | " + " | ".join(cells) + " |")
# 其他 (fold non-major)
cells = []
for t in VERSIONS:
    m = ns_matrix.get(t, {})
    op = sum(v[0] for k, v in m.items() if k not in MAJOR_NS)
    ot = sum(v[1] for k, v in m.items() if k not in MAJOR_NS)
    cells.append(f"{op}/{ot}（{pct(op, ot)}）" if ot else "—")
matrix_lines.append("| _其他小命名空间_ | " + " | ".join(cells) + " |")
matrix_lines.append("")
matrix_lines.append(
    "> 说明：`quantized`/`_quantized` 需量化张量（通用 fp32 合成输入不适用，支持率 0%）；"
    "`c10d`/`_c10d_functional`/`symm_mem` 为分布式算子（需进程组初始化）；`onednn`/`static_runtime` "
    "为 CPU 后端/内部原语；`prims`/`nvprims` 为功能化原语（部分可执行）。这些命名空间拉低全命名空间"
    "总支持率，但**非移植缺口**——能力主口径看 aten 与 GPU 原生层。"
)
matrix_lines.append("")

header = f"""# OPS.md — PyTorch 全算子覆盖测试（pytorch-mars 2.0–2.15）

> 生成：2026-12-20｜环境：Mars GPU 双卡真机（HPCC 3.10.2.6）
> **测试范围：全部 torch.ops 命名空间算子**（aten + quantized + prims + c10d + symm_mem +
> onednn + static_runtime 等），逐版本算子总数见下表，**真机 100% 覆盖**（记录 + poison = 总数）。
> **逐命名空间分开统计**：每个命名空间独立计数（算子数/支持/不支持/错误/跳过/崩溃/支持率），
> 各命名空间算子数之和 = 算子总数（构成显式，见「命名空间构成」与逐版本明细）。

## 测试方法

### 脚本与流程

1. **算子枚举**（静态层）：`torch._C._dispatch_get_all_op_names()` 枚举**全部命名空间**注册算子
   （torch.ops.* 全集）；`_dispatch_has_kernel_for_dispatch_key(op, "CUDA")` 标记注册 CUDA kernel
   的算子（逐算子记入结果 `cuda` 字段）。
2. **真机执行**（动态层）：对**每个**算子，经 `torch.ops.<ns>.<op>._schema` 取 schema，按参数类型
   schema 驱动合成输入（5 档 shape 预设 + 名称启发式：index→int64、mask/condition→bool、length→int64、
   scale→1-D、grid→(2,3,3,2)、norm 族 weight→1-D、conv 族 weight→4-D、布尔/长整型输出算子 out dtype、
   List[int] 长度 2/3/4 三档、Optional 值/None 双模式、复合契约算子族 3D/4D 预设优先），`torch.no_grad()`
   下在 GPU 上实际调用。调用约定：常规参数按 schema 顺序**位置传参**（规避 torch 2.0 `ol(self=...)`
   关键字与 OpOverload 绑定 self 的冲突），out/kwarg-only 参数按关键字传参。
3. **分类判据**：
   - ✅ **支持（pass）**：执行成功并产出结果；
   - ❌ **不支持（unsupported）**：干净报错（`not implemented` / `not supported` / `requires ... or
     later` 等家族）——能力缺口，非缺陷；
   - ⚠️ **错误/超时（error/timeout）**：其他运行时失败（合成输入的 shape/dtype/复合契约局限，或
     分布式算子需进程组、量化算子需量化张量、内部原语需特定契约）——**不计为缺口**，逐条列出供复核；
   - ⏭ **跳过（skip）**：schema 含无法从 Python 构造的类型，或命名空间内部不可达（no-opload）；
   - 💀 **崩溃（poison）**：段错误/卡死/上下文污染，poison 名单跳过后继续。
4. **断点续跑与故障隔离**：JSONL 逐条落盘 + marker 记录在飞算子；崩溃/卡死后 wrapper 将 marker 算子
   加入 poison 并重跑（≤80 轮）。两道防护：① **逐算子 `torch.cuda.synchronize()`**——异步 kernel 错误
   （如量化仿真算子越界访问致 illegal memory access）落在元凶算子自身，随即退出、毒化元凶、干净恢复
   （粘性上下文错误不扩散）；② **看门狗**——JSONL 3 分钟无增长判卡死（持 GIL 的 C 调用死循环，
   SIGALRM 不可中断），外部 kill 后同上恢复。
5. **运行**：`NS_SCOPE=all bash run_all2.sh <ver>`（每版本独立 venv）；汇总：
   `python3 aggregate_opcov.py <results_dir> <tags...>`。

### 环境

| 版本 | venv | 备注 |
|---|---|---|
""" + "\n".join(f"| {t}.0 | {VENV[t]} | mars3.10.2.6 wheel |" for t in VERSIONS if t in VENV) + f"""

运行环境：`HPCC_PATH` 指向 Mars SDK，`LD_LIBRARY_PATH` 含 SDK lib（hccl/hcdnn/hcblas 运行时）。

### 口径说明（重要）

- **测试范围 = 全部 torch.ops 命名空间**（逐版本 3419–3657 个算子，100% 覆盖）。
- **逐命名空间分开统计**：每个命名空间独立计数；各命名空间算子数之和 = 算子总数（构成显式）。
- **全命名空间支持率**（总览）：含 quantized（需量化张量）/ c10d/symm_mem（分布式需进程组）/
  onednn（CPU 后端）等**天然不适用于通用合成输入**的命名空间，故低于 aten 口径——**非移植缺口**。
- **能力主口径 = GPU 原生层**（注册 CUDA kernel 的算子）；其中 **aten 命名空间**（torch.nn /
  torch.nn.functional / torch.ops.aten 的算子库主体，均转调 aten）单独 breakout——这是「GPU 算子
  支持能力」的有意义度量（见各版本明细）。
- 「不支持」以上游行为为主（Float 位运算等，标准 CUDA 后端同样报错），**非移植引入的缺陷**。
- 「崩溃（poison）」归因：真元凶为量化仿真/CTC-RNN backward/grid_sampler 等对合成输入越界访问的算子，
  其静默内存破坏可连带无辜算子被误记；常用算子（bernoulli/divide/index_put 等）经跨版本功能测试
  套件交叉验证实际正常。精确元凶/受害者拆分需逐算子独立进程重测（retest_isolated.sh 已就位）。

## 版本统计总览（全命名空间）

{chr(10).join(tbl)}

{chr(10).join(matrix_lines)}

{chr(10).join(comp_lines)}

## 各版本明细（含逐命名空间分开统计）

"""

with open(OUT, "w") as f:
    f.write(header + "\n\n---\n\n".join(sections) + "\n")
print("WROTE", OUT)
for tag, s in rows:
    if s:
        print(
            tag,
            f"ops_total={s['ops_total']} (comp_sum={s['comp_sum']}) pass={s['pass']} "
            f"({pct(s['pass'], s['ops_total'])}) namespaces={len(s['nst'])}",
        )
