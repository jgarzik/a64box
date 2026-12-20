"""Shared A/B E2E VM harness utilities for a64box vs QEMU 8.2.2 benchmarks.

Provides disposable QCOW2 CoW overlays, matched a64box/QEMU command builders,
SSH readiness and command execution, kernel/systemd health verification,
peak RSS (VmHWM) tracking, clean PSCI poweroff + `qemu-img check`, alternating
A/B round ordering, and ratio summary reporting.
"""

from collections.abc import Callable
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import socket
import statistics
import subprocess
import sys
import time

REPO = Path(__file__).resolve().parent.parent
DEFAULT_A64BOX = REPO / "target" / "release" / "a64box"
DEFAULT_QEMU = "qemu-system-aarch64"
DEFAULT_UBUNTU_DIR = Path.home() / ".cache" / "a64box" / "ubuntu-26.04"
DEFAULT_ALPINE_DIR = Path.home() / ".cache" / "a64box" / "alpine"
EXPECTED_FAILED_UNITS = {"pd-mapper.service"}


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def ssh_run(
    port: int, key: Path, script: str, timeout: int = 600
) -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            "ssh", "-i", str(key), "-p", str(port),
            "-o", "StrictHostKeyChecking=no",
            "-o", "UserKnownHostsFile=/dev/null",
            "-o", "BatchMode=yes",
            "-o", "ConnectTimeout=5",
            "-o", "ServerAliveInterval=15",
            "ubuntu@127.0.0.1",
            "bash", "-euo", "pipefail", "-s",
        ],
        input=script,
        text=True,
        capture_output=True,
        timeout=timeout,
    )


def wait_for_ssh(
    vm: subprocess.Popen, port: int, key: Path, timeout: int = 300
) -> float:
    t0 = time.monotonic()
    deadline = t0 + timeout
    while time.monotonic() < deadline:
        if vm.poll() is not None:
            raise RuntimeError(f"VM exited early rc={vm.returncode} (SSH)")
        try:
            res = ssh_run(port, key, "echo SSH_OK", timeout=10)
            if res.returncode == 0 and "SSH_OK" in res.stdout:
                return time.monotonic() - t0
        except subprocess.TimeoutExpired:
            pass
        time.sleep(0.5)
    raise TimeoutError(f"SSH not ready within {timeout}s")


def check_guest_health(ssh_port: int, key: Path, smp: int) -> None:
    res = ssh_run(
        ssh_port,
        key,
        """
set -e
systemctl is-system-running --wait >/dev/null 2>&1 || true
echo "NPROC=$(nproc)"
echo "FAILED_BEGIN"
systemctl --failed --no-legend --plain || true
echo "FAILED_END"
echo "DMESG_BEGIN"
sudo dmesg | grep -iE -B 5 -A 20 'kernel panic|BUG:|Oops:|Call Trace:|segfault|unhandled' || true
echo "DMESG_END"
""",
        timeout=120,
    )
    if res.returncode != 0:
        raise RuntimeError(f"guest health check failed:\n{res.stderr}")
    out = res.stdout
    if f"NPROC={smp}" not in out:
        raise RuntimeError(f"SMP count mismatch:\n{out}")
    failed = out.split("FAILED_BEGIN\n", 1)[1].split("FAILED_END", 1)[0]
    bad_units = [
        ln.strip()
        for ln in failed.splitlines()
        if ln.strip() and ln.strip().split()[0] not in EXPECTED_FAILED_UNITS
    ]
    if bad_units:
        raise RuntimeError(f"unexpected failed systemd units: {bad_units}")
    dmesg = out.split("DMESG_BEGIN\n", 1)[1].split("DMESG_END", 1)[0].strip()
    if dmesg:
        raise RuntimeError(f"suspicious kernel dmesg:\n{dmesg}")


def vm_peak_rss_mib(pid: int) -> float:
    try:
        status = Path(f"/proc/{pid}/status").read_text()
        m = re.search(r"VmHWM:\s+(\d+)", status)
        return round(int(m.group(1)) / 1024.0, 1) if m else 0.0
    except OSError:
        return 0.0


def run_soak(vm, seconds: int, workload: Callable[[], None]) -> dict:
    """Keep one VM under load. Finish and verify the last batch at the deadline."""
    started = time.monotonic()
    report = started
    batches = 0
    while True:
        workload()
        batches += 1
        now = time.monotonic()
        if now >= report or now - started >= seconds:
            if vm.poll() is not None:
                raise RuntimeError(f"guest exited during soak (rc={vm.returncode})")
            sample = {
                "seconds": round(now - started, 3),
                "batches": batches,
                "peak_rss_mib": vm_peak_rss_mib(vm.pid),
                "open_fds": len(os.listdir(f"/proc/{vm.pid}/fd")),
            }
            print("soak", json.dumps(sample), file=sys.stderr, flush=True)
            if now - started >= seconds:
                return sample
            report = now + 60


def check_soak_args(parser, args):
    if args.soak_seconds is None:
        return
    if args.soak_seconds <= 0 or not args.only or args.runs != 1:
        parser.error("--soak-seconds needs a positive duration, --only and --runs 1")


def qemu_img_check(path: Path) -> None:
    chk = subprocess.run(
        ["qemu-img", "check", str(path)],
        capture_output=True,
        text=True,
    )
    if chk.returncode != 0 or "No errors were found" not in chk.stdout:
        raise RuntimeError(f"qemu-img check failed for {path}:\n{chk.stdout}\n{chk.stderr}")


def create_cow_overlay(base: Path, overlay: Path) -> None:
    """Create a QCOW2 CoW overlay in the same directory as `base` (backing confinement)."""
    assert overlay.parent.resolve() == base.parent.resolve(), (
        f"overlay {overlay} must reside in {base.parent}"
    )
    subprocess.run(
        [
            "qemu-img", "create", "-f", "qcow2",
            "-b", base.name, "-F", "qcow2", str(overlay),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
    )


def build_ubuntu_vm_cmd(
    engine: str,
    a64box_bin: Path,
    qemu_bin: str,
    guest_dir: Path,
    overlay: Path,
    root_uuid: str,
    cpu: str,
    smp: int,
    mem_mib: int,
    ssh_port: int,
    extra_hostfwds: list[str] | None = None,
    extra_drives: list[tuple[Path, str, str]] | None = None,
    kvm: bool = False,
    net_device: str = "virtio-net-device",
    net_device_opts: str = "",
) -> list[str]:
    cmdline = f"console=ttyAMA0 root=UUID={root_uuid} rw"
    fwds = [f"hostfwd=tcp:127.0.0.1:{ssh_port}-:22"] + (extra_hostfwds or [])
    netdev = "user,id=n0," + ",".join(fwds)
    common = [
        "-cpu", cpu,
        "-smp", str(smp),
        "-m", str(mem_mib),
        "-kernel", str(guest_dir / "Image"),
        "-initrd", str(guest_dir / "initrd.img"),
        "-append", cmdline,
        "-drive", f"file={overlay},format=qcow2,if=none,id=d0",
        "-device", "virtio-blk-device,drive=d0",
    ]
    for idx, (path, fmt, extra) in enumerate(extra_drives or [], start=1):
        opt = f"file={path},format={fmt},if=none,id=d{idx}"
        if extra:
            opt += f",{extra}"
        common += ["-drive", opt, "-device", f"virtio-blk-device,drive=d{idx}"]
    net_arg = f"{net_device},netdev=n0"
    if net_device_opts:
        net_arg += f",{net_device_opts}"
    common += [
        "-device", "virtio-rng-device",
        "-netdev", netdev,
        "-device", net_arg,
    ]
    if engine == "a64box":
        head = [str(a64box_bin), "-machine", "virt", "-nographic"]
        if kvm:
            head += ["-accel", "kvm"]
        return head + common
    return [
        qemu_bin,
        "-accel", "tcg,thread=multi",
        "-machine", "virt-8.2,gic-version=2",
        "-nodefaults", "-display", "none", "-serial", "stdio",
    ] + common


@contextmanager
def run_vm(cmd: list[str], env: dict[str, str], log_path: Path):
    with log_path.open("wb") as log:
        with subprocess.Popen(
            cmd, env=env, stdin=subprocess.DEVNULL,
            stdout=log, stderr=subprocess.STDOUT,
        ) as vm:
            try:
                yield vm
            finally:
                if vm.poll() is None:
                    vm.kill()


def poweroff_and_check(
    vm: subprocess.Popen, ssh_port: int, key: Path, overlays: list[Path]
) -> tuple[float, float]:
    peak_mib = vm_peak_rss_mib(vm.pid)
    t0 = time.monotonic()
    try:
        ssh_run(ssh_port, key, "sudo poweroff", timeout=15)
    except (subprocess.TimeoutExpired, OSError):
        pass
    rc = vm.wait(timeout=120)
    dt = time.monotonic() - t0
    if rc != 0:
        raise RuntimeError(f"unclean guest poweroff rc={rc}")
    for ov in overlays:
        qemu_img_check(ov)
    return round(dt, 3), peak_mib


def summarize_ab(
    suite_name: str,
    samples: dict[str, list[dict]],
    stages: list[str],
    json_out: Path | None = None,
    require_faster: bool = True,
) -> int:
    """Print A/B medians & a64box/QEMU ratios; return non-zero if a64box loses a stage."""
    summary: dict = {"suite": suite_name, "medians": {}, "ratios": {}, "samples": samples}
    for eng, rows in samples.items():
        if not rows:
            continue
        summary["medians"][eng] = {
            st: round(statistics.median(r["timings"][st] for r in rows), 3)
            for st in stages
            if st in rows[0]["timings"]
        }
        summary["medians"][eng]["total_s"] = round(
            statistics.median(r["total_s"] for r in rows), 3
        )
        summary["medians"][eng]["peak_rss_mib"] = round(
            statistics.median(r["peak_rss_mib"] for r in rows), 1
        )

    print(f"\n=== {suite_name} MEDIANS ===", file=sys.stderr)
    has_both = "a64box" in summary["medians"] and "qemu" in summary["medians"]
    slower_stages: list[str] = []
    for st in stages + ["total_s"]:
        if has_both and st in summary["medians"]["a64box"] and st in summary["medians"]["qemu"]:
            va = summary["medians"]["a64box"][st]
            vq = summary["medians"]["qemu"][st]
            ratio = round(va / vq, 3) if vq > 0 else 0.0
            speedup = round(vq / va, 2) if va > 0 else 0.0
            summary["ratios"][st] = ratio
            flag = "  <-- SLOWER" if va > vq else ""
            if st != "total_s" and va > vq:
                slower_stages.append(f"{st} ({va:.2f}s vs {vq:.2f}s)")
            print(
                f"  {st:<24} a64box={va:7.2f}s  qemu={vq:7.2f}s  "
                f"ratio={ratio:.2f}x ({speedup:.2f}x speedup){flag}",
                file=sys.stderr,
            )
        else:
            for eng, med in summary["medians"].items():
                if st in med:
                    print(f"  {st:<24} {eng}={med[st]:7.2f}s", file=sys.stderr)

    for eng, med in summary["medians"].items():
        print(f"  peak_rss_mib ({eng:6s})    {med['peak_rss_mib']:.1f} MiB", file=sys.stderr)

    if json_out:
        json_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))

    if require_faster and has_both and slower_stages:
        print(
            f"PERF GATE: a64box slower than QEMU on: {', '.join(slower_stages)}",
            file=sys.stderr,
        )
        return 2
    return 0
