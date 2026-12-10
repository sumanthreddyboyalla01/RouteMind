"""Hardware resource profiling and telemetry collection for local inference."""

from __future__ import annotations

import logging
import os
import platform
import shutil
import subprocess
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone
from typing import Any, Callable, Optional

import psutil
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)


class GpuProbeResult(BaseModel):
    """Result from querying local NVIDIA GPU state."""

    available: bool
    backend: Optional[str] = None
    gpu_name: Optional[str] = None
    utilization_percent: Optional[float] = None
    vram_used_mb: Optional[float] = None
    vram_free_mb: Optional[float] = None
    vram_total_mb: Optional[float] = None
    unavailable_reason: Optional[str] = None


class HardwareInfo(BaseModel):
    """Static hardware environment description for experiment reproducibility."""

    os_name: str
    os_version: str
    machine: str
    cpu_model: str
    physical_cores: Optional[int] = None
    logical_processors: Optional[int] = None
    total_ram_mb: float
    gpu_available: bool
    gpu_backend: Optional[str] = None
    gpu_name: Optional[str] = None
    gpu_total_vram_mb: Optional[float] = None
    gpu_unavailable_reason: Optional[str] = None
    acceleration_info: str


class OllamaProcessTreeMemory(BaseModel):
    """Separated Ollama server, runner/descendant, and private memory telemetry."""

    server_pids: list[int] = Field(default_factory=list)
    runner_pids: list[int] = Field(default_factory=list)
    ollama_server_rss_mb: Optional[float] = None
    ollama_runner_rss_mb: Optional[float] = None
    process_tree_rss_mb: Optional[float] = None
    process_tree_private_mb: Optional[float] = None
    private_memory_metric: Optional[str] = None  # "uss" or "private" or None


class HardwareSnapshot(BaseModel):
    """Point-in-time system, process-tree, and optional GPU telemetry."""

    timestamp_utc: str
    cpu_percent: Optional[float] = None
    ram_used_mb: float
    ram_available_mb: float
    ram_total_mb: float
    ram_percent: float
    process_rss_mb: Optional[float] = None
    ollama_process_rss_mb: Optional[float] = None
    ollama_server_rss_mb: Optional[float] = None
    ollama_runner_rss_mb: Optional[float] = None
    process_tree_rss_mb: Optional[float] = None
    process_tree_private_mb: Optional[float] = None
    private_memory_metric: Optional[str] = None
    gpu_utilization_percent: Optional[float] = None
    gpu_vram_used_mb: Optional[float] = None
    gpu_vram_free_mb: Optional[float] = None
    gpu_vram_total_mb: Optional[float] = None


class HardwareProfileSummary(BaseModel):
    """Resource profile captured before, during (sampled), and after inference.

    Note: Peak metrics reflect periodic background sampling (sampled_peak), not
    exact continuous hardware peak counters. Energy consumption is not measured.
    """

    measurement_type: str = "sampled_peak"
    energy_measured: bool = False
    sample_count: int
    sample_interval_ms: float
    profiling_overhead_ms: float = 0.0
    before: HardwareSnapshot
    after: HardwareSnapshot
    sampled_peak_ram_used_mb: float
    sampled_peak_ram_percent: float
    sampled_min_ram_available_mb: float
    memory_delta_after_mb: float = 0.0
    sampled_peak_ram_delta_mb: float = 0.0
    sampled_peak_cpu_percent: Optional[float] = None
    sampled_peak_process_rss_mb: Optional[float] = None
    sampled_peak_ollama_rss_mb: Optional[float] = None
    sampled_peak_ollama_server_rss_mb: Optional[float] = None
    sampled_peak_ollama_runner_rss_mb: Optional[float] = None
    sampled_peak_process_tree_rss_mb: Optional[float] = None
    sampled_peak_process_tree_private_mb: Optional[float] = None
    sampled_peak_gpu_utilization_percent: Optional[float] = None
    sampled_peak_gpu_vram_used_mb: Optional[float] = None


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _bytes_to_mb(num_bytes: int | float) -> float:
    return float(num_bytes) / (1024.0 * 1024.0)


def _detect_cpu_model() -> str:
    """Return a readable CPU model string across Windows/Linux/macOS."""
    if platform.system() == "Windows":
        try:
            import winreg  # type: ignore[import-not-found]

            key_path = r"HARDWARE\DESCRIPTION\System\CentralProcessor\0"
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, key_path) as key:
                value, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if isinstance(value, str) and value.strip():
                    return value.strip()
        except OSError:
            pass
    proc = platform.processor()
    if proc:
        return proc
    return platform.machine() or "unknown"


def probe_nvidia_smi(timeout_s: float = 3.0) -> GpuProbeResult:
    """Query NVIDIA GPU telemetry using nvidia-smi, returning a graceful fallback if unavailable."""
    exe = shutil.which("nvidia-smi")
    if exe is None:
        return GpuProbeResult(
            available=False,
            unavailable_reason="nvidia-smi executable not found in PATH",
        )

    cmd = [
        exe,
        "--query-gpu=name,utilization.gpu,memory.used,memory.free,memory.total",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return GpuProbeResult(
            available=False,
            unavailable_reason=f"nvidia-smi timed out after {timeout_s}s",
        )
    except OSError as exc:
        return GpuProbeResult(
            available=False,
            unavailable_reason=f"Failed to invoke nvidia-smi: {exc}",
        )

    if proc.returncode != 0:
        err = proc.stderr.strip() or proc.stdout.strip() or f"exit code {proc.returncode}"
        return GpuProbeResult(
            available=False,
            unavailable_reason=f"nvidia-smi returned error: {err}",
        )

    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    if not lines:
        return GpuProbeResult(
            available=False,
            unavailable_reason="nvidia-smi returned no GPU rows",
        )

    total_used = 0.0
    total_free = 0.0
    total_vram = 0.0
    util_values: list[float] = []
    gpu_names: list[str] = []

    for line in lines:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 5:
            continue
        name, util_s, used_s, free_s, total_s = parts[:5]
        gpu_names.append(name)
        try:
            util_values.append(float(util_s))
        except ValueError:
            pass
        try:
            total_used += float(used_s)
            total_free += float(free_s)
            total_vram += float(total_s)
        except ValueError:
            return GpuProbeResult(
                available=False,
                unavailable_reason=f"Could not parse nvidia-smi memory values from: {line}",
            )

    if not gpu_names:
        return GpuProbeResult(
            available=False,
            unavailable_reason="nvidia-smi output could not be parsed",
        )

    avg_util = sum(util_values) / len(util_values) if util_values else None
    return GpuProbeResult(
        available=True,
        backend="nvidia-smi",
        gpu_name=", ".join(gpu_names),
        utilization_percent=avg_util,
        vram_used_mb=total_used,
        vram_free_mb=total_free,
        vram_total_mb=total_vram,
    )


def _discover_ollama_process_tree() -> tuple[list[int], list[int]]:
    """Discover Ollama server PIDs and descendant runner PIDs in one lightweight pass.

    Server PIDs are processes matching 'ollama' whose parent is not another Ollama
    process (plus 'ollama app.exe'). Runner PIDs are all descendants of Ollama roots
    (including child 'ollama.exe runner' or 'llama_server' subprocesses).
    """
    ollama_roots: set[int] = set()
    children_map: dict[int, list[int]] = defaultdict(list)
    names_by_pid: dict[int, str] = {}
    ppid_by_pid: dict[int, Optional[int]] = {}

    try:
        for proc in psutil.process_iter(["pid", "ppid", "name"]):
            try:
                pid = int(proc.info["pid"])
                ppid = proc.info.get("ppid")
                name = (proc.info.get("name") or "").lower()
                names_by_pid[pid] = name
                ppid_by_pid[pid] = int(ppid) if ppid is not None else None
                if ppid is not None:
                    children_map[int(ppid)].append(pid)
                if "ollama" in name:
                    ollama_roots.add(pid)
            except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
                continue
    except Exception as exc:  # pragma: no cover - defensive fallback
        logger.debug("Process tree discovery failed: %s", exc)
        return [], []

    if not ollama_roots:
        return [], []

    # Collect full descendant closure from every Ollama PID
    all_tree_pids: set[int] = set(ollama_roots)
    queue: deque[int] = deque(ollama_roots)
    while queue:
        parent = queue.popleft()
        for child in children_map.get(parent, []):
            if child not in all_tree_pids:
                all_tree_pids.add(child)
                queue.append(child)

    server_pids: list[int] = []
    runner_pids: list[int] = []
    for pid in sorted(all_tree_pids):
        ppid = ppid_by_pid.get(pid)
        name = names_by_pid.get(pid, "")
        # A child spawned under an Ollama daemon whose parent is also an Ollama process
        # (except 'ollama app.exe' -> 'ollama.exe' tray/serve pair? Classify runner if
        # not tray app or if descendant of ollama.exe)
        is_tray_parent = ppid is not None and "app" in names_by_pid.get(ppid, "")
        is_llama_runner = (
            "runner" in name
            or name.startswith("llama")
            or "llama_server" in name
            or "llama-server" in name
        )
        if ppid in all_tree_pids and not is_tray_parent:
            runner_pids.append(pid)
        elif is_llama_runner:
            runner_pids.append(pid)
        else:
            server_pids.append(pid)

    return server_pids, runner_pids


def _read_pid_memory(pid: int) -> tuple[Optional[int], Optional[int], Optional[str]]:
    """Return (rss_bytes, private_bytes, metric_name) for a single PID safely and fast."""
    try:
        proc = psutil.Process(pid)
        mem_info = proc.memory_info()
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
        return None, None, None

    rss_bytes = int(mem_info.rss)
    # On Windows, memory_info().private is an O(1) kernel read (<0.05ms vs >100ms for full_info USS)
    if hasattr(mem_info, "private") and mem_info.private is not None:
        return rss_bytes, int(mem_info.private), "private"

    try:
        full_info = proc.memory_full_info()
        if hasattr(full_info, "uss") and full_info.uss is not None:
            return rss_bytes, int(full_info.uss), "uss"
    except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess, Exception):
        pass

    return rss_bytes, None, None


def _measure_process_tree_memory(
    server_pids: list[int],
    runner_pids: list[int],
) -> OllamaProcessTreeMemory:
    """Measure RSS and non-overlapping private memory across the Ollama process tree."""
    if not server_pids and not runner_pids:
        return OllamaProcessTreeMemory()

    seen_pids: set[int] = set()
    server_rss = 0
    server_found = False
    runner_rss = 0
    runner_found = False
    total_private = 0
    private_found = False
    metric_used: Optional[str] = None

    for pid in server_pids:
        if pid in seen_pids:
            continue
        seen_pids.add(pid)
        rss, priv, metric = _read_pid_memory(pid)
        if rss is not None:
            server_rss += rss
            server_found = True
        if priv is not None:
            total_private += priv
            private_found = True
            metric_used = metric_used or metric

    for pid in runner_pids:
        if pid in seen_pids:
            continue
        seen_pids.add(pid)
        rss, priv, metric = _read_pid_memory(pid)
        if rss is not None:
            runner_rss += rss
            runner_found = True
        if priv is not None:
            total_private += priv
            private_found = True
            metric_used = metric_used or metric

    total_rss = (server_rss if server_found else 0) + (runner_rss if runner_found else 0)
    any_found = server_found or runner_found

    return OllamaProcessTreeMemory(
        server_pids=server_pids,
        runner_pids=runner_pids,
        ollama_server_rss_mb=_bytes_to_mb(server_rss) if server_found else None,
        ollama_runner_rss_mb=_bytes_to_mb(runner_rss) if runner_found else None,
        process_tree_rss_mb=_bytes_to_mb(total_rss) if any_found else None,
        process_tree_private_mb=_bytes_to_mb(total_private) if private_found else None,
        private_memory_metric=metric_used,
    )


class HardwareProfiler:
    """Collects static hardware specs and point-in-time/sampled resource metrics."""

    def __init__(
        self,
        sample_interval_ms: float = 200.0,
        enable_nvidia_smi: bool = True,
        nvidia_smi_timeout_s: float = 3.0,
        gpu_probe_fn: Optional[Callable[[], GpuProbeResult]] = None,
        measure_ollama_rss: bool = True,
        ollama_pid_cache_ttl_s: float = 15.0,
        process_tree_fn: Optional[Callable[[], tuple[list[int], list[int]]]] = None,
    ) -> None:
        self._sample_interval_ms = sample_interval_ms
        self._enable_nvidia_smi = enable_nvidia_smi
        self._nvidia_smi_timeout_s = nvidia_smi_timeout_s
        self._gpu_probe_fn = gpu_probe_fn
        self._measure_ollama_rss = measure_ollama_rss
        self._ollama_pid_cache_ttl_s = ollama_pid_cache_ttl_s
        self._process_tree_fn = process_tree_fn
        self._cached_server_pids: list[int] = []
        self._cached_runner_pids: list[int] = []
        self._last_pid_discovery_ts: float = 0.0
        self._nvidia_smi_checked: bool = False
        self._nvidia_smi_available_exe: Optional[str] = None
        self._current_process = psutil.Process(os.getpid())
        try:
            psutil.cpu_percent(interval=None)
        except Exception:
            pass

    def invalidate_pid_cache(self) -> None:
        """Force re-discovery of Ollama server and runner PIDs on the next snapshot."""
        self._cached_server_pids = []
        self._cached_runner_pids = []
        self._last_pid_discovery_ts = 0.0

    def _get_ollama_tree_memory(
        self, allow_pid_refresh: bool = True
    ) -> OllamaProcessTreeMemory:
        if not self._measure_ollama_rss:
            return OllamaProcessTreeMemory()

        now = time.monotonic()
        cache_empty = not (self._cached_server_pids or self._cached_runner_pids)
        cache_expired = (now - self._last_pid_discovery_ts) >= self._ollama_pid_cache_ttl_s
        if allow_pid_refresh and (cache_empty or cache_expired):
            discover = self._process_tree_fn or _discover_ollama_process_tree
            self._cached_server_pids, self._cached_runner_pids = discover()
            self._last_pid_discovery_ts = now

        return _measure_process_tree_memory(
            self._cached_server_pids, self._cached_runner_pids
        )

    def _probe_gpu(self) -> GpuProbeResult:
        if self._gpu_probe_fn is not None:
            return self._gpu_probe_fn()
        if not self._enable_nvidia_smi:
            return GpuProbeResult(
                available=False,
                unavailable_reason="NVIDIA GPU monitoring disabled by configuration",
            )
        if not self._nvidia_smi_checked:
            self._nvidia_smi_available_exe = shutil.which("nvidia-smi")
            self._nvidia_smi_checked = True
        if self._nvidia_smi_available_exe is None:
            return GpuProbeResult(
                available=False,
                unavailable_reason="nvidia-smi executable not found in PATH",
            )
        return probe_nvidia_smi(timeout_s=self._nvidia_smi_timeout_s)

    def get_hardware_info(self) -> HardwareInfo:
        """Return static system hardware and acceleration capabilities."""
        vm = psutil.virtual_memory()
        gpu = self._probe_gpu()
        if gpu.available:
            accel = f"NVIDIA GPU detected ({gpu.gpu_name}) via {gpu.backend}"
        else:
            accel = f"CPU-only monitoring ({gpu.unavailable_reason or 'no supported GPU'})"

        return HardwareInfo(
            os_name=platform.system(),
            os_version=platform.platform(),
            machine=platform.machine(),
            cpu_model=_detect_cpu_model(),
            physical_cores=psutil.cpu_count(logical=False),
            logical_processors=psutil.cpu_count(logical=True),
            total_ram_mb=_bytes_to_mb(vm.total),
            gpu_available=gpu.available,
            gpu_backend=gpu.backend,
            gpu_name=gpu.gpu_name,
            gpu_total_vram_mb=gpu.vram_total_mb,
            gpu_unavailable_reason=gpu.unavailable_reason,
            acceleration_info=accel,
        )

    def take_snapshot(
        self,
        cpu_interval: Optional[float] = None,
        allow_pid_refresh: bool = True,
    ) -> HardwareSnapshot:
        """Capture a single resource snapshot across CPU, RAM, Ollama process tree, and GPU."""
        vm = psutil.virtual_memory()
        try:
            cpu_pct: Optional[float] = float(psutil.cpu_percent(interval=cpu_interval))
        except Exception:
            cpu_pct = None

        try:
            proc_rss_mb: Optional[float] = _bytes_to_mb(
                self._current_process.memory_info().rss
            )
        except Exception:
            proc_rss_mb = None

        tree_mem = self._get_ollama_tree_memory(allow_pid_refresh=allow_pid_refresh)
        gpu = self._probe_gpu()

        return HardwareSnapshot(
            timestamp_utc=_utc_now_iso(),
            cpu_percent=cpu_pct,
            ram_used_mb=_bytes_to_mb(vm.used),
            ram_available_mb=_bytes_to_mb(vm.available),
            ram_total_mb=_bytes_to_mb(vm.total),
            ram_percent=float(vm.percent),
            process_rss_mb=proc_rss_mb,
            ollama_process_rss_mb=tree_mem.process_tree_rss_mb,
            ollama_server_rss_mb=tree_mem.ollama_server_rss_mb,
            ollama_runner_rss_mb=tree_mem.ollama_runner_rss_mb,
            process_tree_rss_mb=tree_mem.process_tree_rss_mb,
            process_tree_private_mb=tree_mem.process_tree_private_mb,
            private_memory_metric=tree_mem.private_memory_metric,
            gpu_utilization_percent=gpu.utilization_percent if gpu.available else None,
            gpu_vram_used_mb=gpu.vram_used_mb if gpu.available else None,
            gpu_vram_free_mb=gpu.vram_free_mb if gpu.available else None,
            gpu_vram_total_mb=gpu.vram_total_mb if gpu.available else None,
        )

    def monitor_session(self) -> ResourceMonitorSession:
        """Return a context manager that samples hardware before, during, and after work."""
        return ResourceMonitorSession(
            profiler=self,
            sample_interval_ms=self._sample_interval_ms,
        )


def _max_optional(values: list[Optional[float]]) -> Optional[float]:
    present = [v for v in values if v is not None]
    return max(present) if present else None


class ResourceMonitorSession:
    """Context manager sampling system resources before, during, and after inference."""

    def __init__(self, profiler: HardwareProfiler, sample_interval_ms: float = 200.0) -> None:
        self._profiler = profiler
        self._sample_interval_ms = sample_interval_ms
        self._samples: list[HardwareSnapshot] = []
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._before: Optional[HardwareSnapshot] = None
        self._after: Optional[HardwareSnapshot] = None
        self._overhead_ms: float = 0.0
        self.summary: Optional[HardwareProfileSummary] = None

    @property
    def samples(self) -> list[HardwareSnapshot]:
        return list(self._samples)

    def _poll_loop(self) -> None:
        interval_s = max(self._sample_interval_ms / 1000.0, 0.025)
        while not self._stop_event.wait(interval_s):
            t0 = time.perf_counter()
            snap = self._profiler.take_snapshot(cpu_interval=None, allow_pid_refresh=False)
            self._overhead_ms += (time.perf_counter() - t0) * 1000.0
            self._samples.append(snap)

    def __enter__(self) -> ResourceMonitorSession:
        t0 = time.perf_counter()
        self._before = self._profiler.take_snapshot(cpu_interval=None, allow_pid_refresh=True)
        self._overhead_ms += (time.perf_counter() - t0) * 1000.0
        self._samples = [self._before]
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._poll_loop,
            name="routemind-hw-sampler",
            daemon=True,
        )
        self._thread.start()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        t0 = time.perf_counter()
        self._after = self._profiler.take_snapshot(cpu_interval=None, allow_pid_refresh=True)
        self._overhead_ms += (time.perf_counter() - t0) * 1000.0

        all_samples = list(self._samples) + [self._after]
        before = self._before or all_samples[0]
        peak_ram = max(s.ram_used_mb for s in all_samples)

        self.summary = HardwareProfileSummary(
            sample_count=len(all_samples),
            sample_interval_ms=self._sample_interval_ms,
            profiling_overhead_ms=self._overhead_ms,
            before=before,
            after=self._after,
            sampled_peak_ram_used_mb=peak_ram,
            sampled_peak_ram_percent=max(s.ram_percent for s in all_samples),
            sampled_min_ram_available_mb=min(s.ram_available_mb for s in all_samples),
            memory_delta_after_mb=self._after.ram_used_mb - before.ram_used_mb,
            sampled_peak_ram_delta_mb=peak_ram - before.ram_used_mb,
            sampled_peak_cpu_percent=_max_optional(
                [s.cpu_percent for s in all_samples]
            ),
            sampled_peak_process_rss_mb=_max_optional(
                [s.process_rss_mb for s in all_samples]
            ),
            sampled_peak_ollama_rss_mb=_max_optional(
                [s.ollama_process_rss_mb for s in all_samples]
            ),
            sampled_peak_ollama_server_rss_mb=_max_optional(
                [s.ollama_server_rss_mb for s in all_samples]
            ),
            sampled_peak_ollama_runner_rss_mb=_max_optional(
                [s.ollama_runner_rss_mb for s in all_samples]
            ),
            sampled_peak_process_tree_rss_mb=_max_optional(
                [s.process_tree_rss_mb for s in all_samples]
            ),
            sampled_peak_process_tree_private_mb=_max_optional(
                [s.process_tree_private_mb for s in all_samples]
            ),
            sampled_peak_gpu_utilization_percent=_max_optional(
                [s.gpu_utilization_percent for s in all_samples]
            ),
            sampled_peak_gpu_vram_used_mb=_max_optional(
                [s.gpu_vram_used_mb for s in all_samples]
            ),
        )
