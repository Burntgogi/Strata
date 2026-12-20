#!/usr/bin/env python3
import os
import re
import shutil
import subprocess
import sys
import time

HF_BASE = "https://huggingface.co/strata-engine/NemoChonk-Nano-95B-A7B-Preview-Strata/resolve/main"
SEARCH_DIRS = ["/models", "/data", "/opt", "/srv", os.path.expanduser("~"), "/tmp"]


def free_gb(path: str) -> float:
    st = shutil.disk_usage(path)
    return st.free / (1024.0 ** 3)


def find_existing_pack(filename: str) -> str | None:
    for root in SEARCH_DIRS:
        if not root or not os.path.isdir(root):
            continue
        for dp, dns, fns in os.walk(root):
            # avoid descending into giant or unrelated trees
            dns[:] = [d for d in dns if d not in (".git", "node_modules", ".cache", "oneapi", "proc", "sys")]
            if filename in fns:
                p = os.path.join(dp, filename)
                if os.path.getsize(p) > 500_000_000:
                    return p
    return None


def ensure_pack(filename: str, work_dir: str, need_gb: float) -> tuple[str | None, bool]:
    existing = find_existing_pack(filename)
    if existing:
        print(f"[pack] reusing pre-existing {existing} ({os.path.getsize(existing)/1073741824.0:.2f} GiB)", flush=True)
        return existing, False
    avail = free_gb(work_dir)
    if avail < need_gb:
        print(f"[pack] SKIP {filename}: only {avail:.1f} GiB free < {need_gb:.1f} GiB needed", flush=True)
        return None, False
    dst = os.path.join(work_dir, filename)
    url = f"{HF_BASE}/{filename}"
    print(f"[pack] downloading {filename} from {url} (free {avail:.1f} GiB)...", flush=True)
    t0 = time.time()
    rc = subprocess.call(["curl", "-fsSL", "--retry", "3", "--connect-timeout", "30", "-o", dst, url])
    if rc != 0 or not os.path.isfile(dst):
        print(f"[pack] ERROR downloading {filename} (rc={rc})", flush=True)
        return None, False
    print(f"[pack] downloaded {filename} ({os.path.getsize(dst)/1073741824.0:.2f} GiB) in {time.time()-t0:.1f}s", flush=True)
    return dst, True


SUMMARY_LINES: list[str] = []


def run_cmd(label: str, cmd: list[str], extra_env: dict[str, str] | None = None, timeout: int = 900) -> tuple[int, str]:
    env = os.environ.copy()
    env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")
    if extra_env:
        env.update(extra_env)
    print(f"\n==================== {label} ====================", flush=True)
    print("CMD:", " ".join(cmd), "EXTRA_ENV:", extra_env or {}, flush=True)
    t0 = time.time()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env, timeout=timeout)
    dt = time.time() - t0
    print(p.stdout, flush=True)
    print(f"---- {label} rc={p.returncode} elapsed={dt:.1f}s ----", flush=True)
    for ln in p.stdout.splitlines():
        if (
            ln.startswith("SPEED ")
            or ln.startswith("SPEC ")
            or "pp-pool" in ln
            or "tier-pool" in ln
            or "experts:" in ln
            or "tok/s" in ln
        ):
            SUMMARY_LINES.append(f"[{label}] {ln.strip()}")
    return p.returncode, p.stdout


def parse_gen_lines(out: str) -> dict[str, list[int]]:
    res = {}
    for ln in out.splitlines():
        m = re.match(r"^(\S+)\s+prompt\s+\d+\s+gen\s+([0-9 ]+)\s+\|", ln)
        if m:
            res[m.group(1)] = [int(x) for x in m.group(2).strip().split()]
    return res


def check_parity(label: str, plain_out: str, spec_out: str) -> bool:
    gp = parse_gen_lines(plain_out)
    gs = parse_gen_lines(spec_out)
    if not gp or not gs:
        print(f"[PARITY {label}] MISSING gen lines (plain={len(gp)} spec={len(gs)})", flush=True)
        return False
    tot = 0
    matched = 0
    for k, vp in gp.items():
        vs = gs.get(k, [])
        n = min(len(vp), len(vs))
        for i in range(n):
            tot += 1
            if vp[i] == vs[i]:
                matched += 1
        if vp[:n] != vs[:n]:
            print(f"[PARITY {label}] MISMATCH on {k}: plain={vp[:n]} spec={vs[:n]}", flush=True)
    ok = (tot > 0 and matched == tot)
    print(f"[PARITY {label}] {matched}/{tot} exact greedy tokens ({'PASS' if ok else 'FAIL'})", flush=True)
    return ok


def test_serve_prefix_cache(binp: str, pack: str, dmtp5: str) -> bool:
    print("\n==================== SERVE PREFIX-CACHE + DMTP-5 + LOOK ====================", flush=True)
    env = os.environ.copy()
    env.setdefault("ONEAPI_DEVICE_SELECTOR", "level_zero:gpu")
    cmd = [binp, "--pack", pack, "--dmtp5", dmtp5, "--ctx", "131072", "--serve", "--prefix-cache", "1"]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, bufsize=1, env=env)
    ready = False
    for line in proc.stdout:
        line = line.rstrip("\n")
        print(f"[serve] {line}", flush=True)
        if line.startswith("READY "):
            ready = True
            break
    if not ready:
        err = proc.stderr.read()
        print(f"[serve] FAILED before READY:\n{err}", flush=True)
        return False

    # Turn 1: 48-token prefix; Turn 2: same 48-token prefix + 16 new tokens -> must emit RESUME 48 AND accepted > 0!
    base_prefix = [
        1, 1044, 1769, 1047, 8768, 1044, 103715, 1046, 53910, 22607, 7918, 1913, 13197, 1046, 40026, 6817,
        42409, 1063, 3643, 1046, 199366, 21039, 5117, 1044, 71374, 1044, 25950, 1046, 53910, 10625, 1784, 1309,
        1453, 1032, 1048, 1708, 1358, 19438, 13514, 4660, 1818, 1110, 4714, 1527, 2746, 76338, 3771, 1284,
    ]
    turn2 = base_prefix + [1784, 1309, 1453, 1032, 4660, 1058, 3944, 1309, 1460, 16979, 1452, 1284, 13442, 1284, 1784, 1309]

    def send_gen(toks: list[int], max_new: int = 32):
        csv = ",".join(map(str, toks))
        proc.stdin.write(f"GEN {max_new} temp=0 {csv}\n")
        proc.stdin.flush()
        resumed = 0
        out_toks = []
        done_line = ""
        for ln in proc.stdout:
            ln = ln.rstrip("\n")
            if ln.startswith("RESUME "):
                resumed = int(ln.split()[1])
                print(f"[serve] {ln}", flush=True)
            elif ln.startswith("T "):
                out_toks.append(int(ln.split()[1]))
            elif ln.startswith("PP "):
                print(f"[serve] {ln}", flush=True)
            elif ln.startswith("DONE "):
                done_line = ln
                print(f"[serve] {ln}", flush=True)
                break
        return resumed, out_toks, done_line

    r1, t1, d1 = send_gen(base_prefix, 32)
    r2, t2, d2 = send_gen(turn2, 32)
    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait(timeout=30)

    # Check Turn 2 resumed AND accepted > 0
    parts = d2.split()
    acc2 = int(parts[6]) if len(parts) > 7 else 0
    drf2 = int(parts[7]) if len(parts) > 7 else 0
    ok = (r2 == len(base_prefix) and drf2 > 0 and len(t2) == 32)
    print(f"[SERVE PREFIX-MTP] turn1_toks={len(t1)} turn2_resumed={r2}/{len(base_prefix)} turn2_acc={acc2}/{drf2} ({'PASS' if ok else 'FAIL'})", flush=True)
    return ok


def write_prompts(work_dir: str) -> str:
    # Realistic NemoChonk Tekken token sequences (prose + code + structured repetition)
    prompts = [
        ("p_prose", [1, 1044, 1327, 12878, 2117, 1761, 56297, 1721, 1327, 48387, 112329, 217619, 1327, 21945, 1044, 1413, 1327, 5483, 14740, 2117, 13762, 1320, 3559, 6675, 3719, 1058, 1549, 9034, 1913, 9643, 1327, 38028]),
        ("p_code", [1, 4660, 1058, 3944, 1309, 1460, 16979, 1452, 1284, 13442, 1284, 1784, 1309, 1453, 1032, 1048, 1708, 1358, 19438, 13514, 4660, 1818, 1110, 4714, 1527, 2746, 76338, 3771, 1284, 1784, 1309, 1453, 1032, 4660, 1058, 3944, 1309, 1460, 16979, 1452, 1284, 13442, 1284, 1784, 1309, 1453, 1032]),
        ("p_reason", [1, 3351, 17391, 1380, 1049, 1046, 2647, 1044, 1761, 1708, 1045, 10262, 1058, 1380, 1049, 1046, 2647, 1677, 1380, 1048, 1046, 2647, 1354, 203845, 1049, 1046, 1585, 3163, 1045, 106632, 1058, 1380, 1049]),
    ]
    pfile = os.path.join(work_dir, "bench_prompts.txt")
    with open(pfile, "w") as f:
        for nm, ids in prompts:
            f.write(nm + " " + " ".join(map(str, ids)) + "\n")
    return pfile


def main() -> int:
    binp, repacker, work_dir = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(work_dir, exist_ok=True)
    pfile = write_prompts(work_dir)
    all_ok = True

    dmtp5, dmtp5_dl = ensure_pack("NemoChonk-Nano-95B-A7B-DMTP5.strata", work_dir, 2.0)
    if not dmtp5:
        return 1

    # ---- 1. COMPACT S8_K ----
    compact, compact_dl = ensure_pack("NemoChonk-Nano-95B-A7B-Compact.strata", work_dir, 38.0)
    if compact:
        # 1a. Conservative Item 5 check: NCSY_NO_PP_POOL=1 (plain vs DMTP-5 parity + 4K speed)
        rc_p, out_p = run_cmd("Compact S8_K plain (NCSY_NO_PP_POOL=1)", [
            binp, "--pack", compact, "--ctx", "131072", "--prompts", pfile, "--gen", "32",
            "--speed", "4096", "--speed-decode", "128", "--speed-tokens", pfile,
        ], {"NCSY_NO_PP_POOL": "1"})
        rc_s, out_s = run_cmd("Compact S8_K DMTP-5+LOOK (NCSY_NO_PP_POOL=1)", [
            binp, "--pack", compact, "--dmtp5", dmtp5, "--ctx", "131072", "--prompts", pfile, "--gen", "32",
            "--speed", "4096", "--speed-decode", "128", "--speed-tokens", pfile,
        ], {"NCSY_NO_PP_POOL": "1"})
        all_ok &= (rc_p == 0 and rc_s == 0 and check_parity("Compact-S8K-NoPP", out_p, out_s))

        # 1b. Borrowed pp-pool CH_PP=2048
        rc_2k, out_2k = run_cmd("Compact S8_K DMTP-5+LOOK (CH_PP=2048)", [
            binp, "--pack", compact, "--dmtp5", dmtp5, "--ctx", "131072",
            "--speed", "4096", "--speed-decode", "128", "--speed-tokens", pfile,
        ], {"NCSY_PP_CHUNK": "2048"})
        all_ok &= (rc_2k == 0)

        # 1c. Borrowed pp-pool CH_PP=4096 (default) at 4K & 32K + parity!
        rc_4k, out_4k = run_cmd("Compact S8_K DMTP-5+LOOK (CH_PP=4096, 4K+32K)", [
            binp, "--pack", compact, "--dmtp5", dmtp5, "--ctx", "131072", "--prompts", pfile, "--gen", "32",
            "--speed", "4096_32768", "--speed-decode", "128", "--speed-tokens", pfile,
        ])
        all_ok &= (rc_4k == 0 and check_parity("Compact-S8K-PP4096", out_p, out_4k))

        # 1d. Live --serve --dmtp5 --prefix-cache 1 test
        all_ok &= test_serve_prefix_cache(binp, compact, dmtp5)

        # 1e. Context resizing: 1M on 32 GB B70 + 512K on simulated 12 GB B580
        rc_1m, _ = run_cmd("Compact S8_K 1M context (--ctx 1048576)", [
            binp, "--pack", compact, "--ctx", "1048576", "--speed", "4096", "--speed-decode", "64", "--speed-tokens", pfile,
        ])
        rc_b580, _ = run_cmd("Compact S8_K simulated 12GB B580 512K (--vram-gib 11.5 --ctx 524288)", [
            binp, "--pack", compact, "--vram-gib", "11.5", "--ctx", "524288", "--speed", "2048", "--speed-decode", "32", "--speed-tokens", pfile,
        ])
        all_ok &= (rc_1m == 0 and rc_b580 == 0)

        # 1f. Compact S4_K-Trunk benchmark (if disk allows!)
        if os.path.isfile(repacker) and free_gb(work_dir) >= 40.0:
            cs4 = os.path.join(work_dir, "Compact-S4Trunk.strata")
            rc_rp, _ = run_cmd("Repack Compact -> S4_K-Trunk", [repacker, compact, cs4])
            if rc_rp == 0 and os.path.isfile(cs4):
                rc_cs4_p, out_cs4_p = run_cmd("Compact S4_K-Trunk plain (4K)", [
                    binp, "--pack", cs4, "--ctx", "131072", "--prompts", pfile, "--gen", "32",
                    "--speed", "4096", "--speed-decode", "128", "--speed-tokens", pfile,
                ])
                rc_cs4_s, out_cs4_s = run_cmd("Compact S4_K-Trunk DMTP-5+LOOK (CH_PP=4096, 4K+32K)", [
                    binp, "--pack", cs4, "--dmtp5", dmtp5, "--ctx", "131072", "--prompts", pfile, "--gen", "32",
                    "--speed", "4096_32768", "--speed-decode", "128", "--speed-tokens", pfile,
                ])
                all_ok &= (rc_cs4_p == 0 and rc_cs4_s == 0 and check_parity("Compact-S4K", out_cs4_p, out_cs4_s))
                os.remove(cs4)

        if compact_dl and os.path.isfile(compact):
            os.remove(compact)

    # ---- 2. ULTRA S8_K & S4_K-Trunk ----
    ultra, ultra_dl = ensure_pack("NemoChonk-Nano-95B-A7B-Ultra.strata", work_dir, 54.0)
    if ultra:
        rc_up, out_up = run_cmd("Ultra S8_K plain (4K)", [
            binp, "--pack", ultra, "--ctx", "131072", "--prompts", pfile, "--gen", "32",
            "--speed", "4096", "--speed-decode", "128", "--speed-tokens", pfile,
        ])
        rc_us, out_us = run_cmd("Ultra S8_K DMTP-5+LOOK (CH_PP=4096, 4K+32K)", [
            binp, "--pack", ultra, "--dmtp5", dmtp5, "--ctx", "131072", "--prompts", pfile, "--gen", "32",
            "--speed", "4096_32768", "--speed-decode", "128", "--speed-tokens", pfile,
        ])
        all_ok &= (rc_up == 0 and rc_us == 0 and check_parity("Ultra-S8K", out_up, out_us))

        if os.path.isfile(repacker) and free_gb(work_dir) >= 54.0:
            us4 = os.path.join(work_dir, "Ultra-S4Trunk.strata")
            rc_rp, _ = run_cmd("Repack Ultra -> S4_K-Trunk", [repacker, ultra, us4])
            if rc_rp == 0 and os.path.isfile(us4):
                rc_us4_p, out_us4_p = run_cmd("Ultra S4_K-Trunk plain (4K)", [
                    binp, "--pack", us4, "--ctx", "131072", "--prompts", pfile, "--gen", "32",
                    "--speed", "4096", "--speed-decode", "128", "--speed-tokens", pfile,
                ])
                rc_us4_s, out_us4_s = run_cmd("Ultra S4_K-Trunk DMTP-5+LOOK (CH_PP=4096, 4K+32K)", [
                    binp, "--pack", us4, "--dmtp5", dmtp5, "--ctx", "131072", "--prompts", pfile, "--gen", "32",
                    "--speed", "4096_32768", "--speed-decode", "128", "--speed-tokens", pfile,
                ])
                all_ok &= (rc_us4_p == 0 and rc_us4_s == 0 and check_parity("Ultra-S4K", out_us4_p, out_us4_s))
                os.remove(us4)

        if ultra_dl and os.path.isfile(ultra):
            os.remove(ultra)

    print("\n==================== SUMMARY ====================", flush=True)
    for ln in SUMMARY_LINES:
        print(ln, flush=True)
    print(f"\n==== FINAL MATRIX STATUS: {'ALL PASS' if all_ok else 'FAILED'} ====", flush=True)
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
