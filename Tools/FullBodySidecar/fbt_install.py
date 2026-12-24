"""Explicit full-body runtime setup. Capture, enumeration and replay never install anything."""

import ctypes
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import urllib.request


def configure_stdio():
    """Windows のパイプは cp932 になる。VRCast は UTF-8 で読むので、進捗の日本語を合わせる。"""
    # 子の pip ややり直した Python も、起動時から UTF-8 で書く
    os.environ["PYTHONIOENCODING"] = "utf-8"
    os.environ["PYTHONUTF8"] = "1"
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            # このプロセスのパイプも UTF-8 に変える（途中の文字は置き換える）
            reconfigure(encoding="utf-8", errors="replace")
        except (OSError, ValueError):
            continue


configure_stdio()

SUPPORTED_MINORS = (12, 13, 11, 14, 10)


def version_supported(info=None):
    """この Python で取得に必要な wheel が揃うか。"""
    info = sys.version_info if info is None else info
    return info[0] == 3 and info[1] in SUPPORTED_MINORS


def player_data_dir():
    """ビルドしたアプリなら VRCast_Data。エディターのスクリプトなら None。"""
    here = Path(__file__).resolve()
    if here.parent.name != "FullBodySidecar" or here.parent.parent.name != "StreamingAssets":
        return None
    data = here.parent.parent.parent
    if not data.name.endswith("_Data"):
        return None
    return data


def player_model_dir():
    """ビルドしたアプリなら VRCast_Data/models/FullBody。エディターなら None。"""
    data = player_data_dir()
    if data is None:
        return None
    return data / "models" / "FullBody"


def model_dir(explicit):
    """保存先。アプリの本体では exe の隣の VRCast_Data。それ以外は指定か %LOCALAPPDATA%。"""
    if explicit:
        return Path(explicit)
    player = player_model_dir()
    if player is not None:
        return player
    root = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(root) / "VRCast" / "models" / "FullBody"


def python_root():
    """仮想環境の親。アプリでは VRCast_Data/python。エディターでは %LOCALAPPDATA%。"""
    data = player_data_dir()
    if data is not None:
        return data / "python"
    root = os.environ.get("LOCALAPPDATA") or str(Path.home())
    return Path(root) / "VRCast" / "python"


def _inside(path, root):
    """path が root の中なら True。"""
    try:
        Path(path).resolve().relative_to(Path(root).resolve())
        return True
    except (ValueError, OSError):
        return False


def venv_python_for(minor):
    """その版の仮想環境の python.exe。"""
    return python_root() / f"full-body-{minor}" / "Scripts" / "python.exe"


def venv_minor(python_exe):
    """pyvenv.cfg の version から 3.x の x を読む。仮想環境でなければ None。"""
    cfg = Path(python_exe).resolve().parent.parent / "pyvenv.cfg"
    if not cfg.exists():
        return None
    for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
        if not line.lower().startswith("version"):
            continue
        parts = line.split("=", 1)[-1].strip().split(".")
        if len(parts) >= 2 and parts[0] == "3" and parts[1].isdigit():
            return int(parts[1])
    return None


def installed_pythons():
    """py -0p に出る 3.x の python.exe。"""
    py = shutil.which("py")
    if py is None:
        windows = os.environ.get("SystemRoot") or r"C:\Windows"
        candidate = Path(windows) / "py.exe"
        py = str(candidate) if candidate.exists() else None
    if py is None:
        return {}
    try:
        output = subprocess.check_output([py, "-0p"], text=True, encoding="utf-8", errors="replace")
    except (OSError, subprocess.CalledProcessError):
        return {}
    found = {}
    for line in output.splitlines():
        match = re.search(r"-V:3\.(\d+)\s+\*?\s*(.+\.exe)\s*$", line.strip(), re.IGNORECASE)
        if match:
            found[int(match.group(1))] = match.group(2).strip().strip('"')
    return found


def base_python():
    """仮想環境の元にする Python。優先は 3.12。"""
    found = installed_pythons()
    for minor in SUPPORTED_MINORS:
        path = found.get(minor)
        if path and Path(path).exists():
            return minor, Path(path)
    return None, None


def venv_python():
    """パッケージを入れる python.exe。アプリでは VRCast_Data の仮想環境を優先する。"""
    current = Path(sys.executable)
    if (
        version_supported()
        and venv_minor(current) in SUPPORTED_MINORS
        and _inside(current, python_root())
    ):
        return current
    for minor in SUPPORTED_MINORS:
        candidate = venv_python_for(minor)
        if candidate.exists() and venv_minor(candidate) == minor:
            return candidate
    minor, _base = base_python()
    return venv_python_for(12 if minor is None else minor)


def run_attached(command, env):
    """子を起動して待つ。このプロセスが落ちたら、できる範囲で子も終わる。"""
    process = subprocess.Popen(command, env=env)
    job = _job_killing_children()
    handle = getattr(process, "_handle", None)
    if os.name != "nt":
        return process.wait()
    kernel = ctypes.windll.kernel32
    kernel.AssignProcessToJobObject.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    kernel.AssignProcessToJobObject.restype = ctypes.c_int
    if job is not None and handle:
        assigned = kernel.AssignProcessToJobObject(job, handle)
        if assigned:
            # 待っているあいだ閉じない。親が殺されるとハンドルごと閉じ、子も終わる
            process.vrcast_job = job
        else:
            kernel.CloseHandle(job)
    return process.wait()


def _job_killing_children():
    """子プロセスを、このプロセスの終了といっしょに止めるジョブ。失敗したら None。"""
    if os.name != "nt":
        return None
    kernel = ctypes.windll.kernel32
    kernel.CreateJobObjectW.restype = ctypes.c_void_p
    kernel.CreateJobObjectW.argtypes = [ctypes.c_void_p, ctypes.c_wchar_p]

    class Basic(ctypes.Structure):
        """JOBOBJECT_BASIC_LIMIT_INFORMATION。"""

        _fields_ = [
            ("PerProcessUserTimeLimit", ctypes.c_int64),
            ("PerJobUserTimeLimit", ctypes.c_int64),
            ("LimitFlags", ctypes.c_uint32),
            ("MinimumWorkingSetSize", ctypes.c_size_t),
            ("MaximumWorkingSetSize", ctypes.c_size_t),
            ("ActiveProcessLimit", ctypes.c_uint32),
            ("Affinity", ctypes.c_size_t),
            ("PriorityClass", ctypes.c_uint32),
            ("SchedulingClass", ctypes.c_uint32),
        ]

    class Extended(ctypes.Structure):
        """JOBOBJECT_EXTENDED_LIMIT_INFORMATION の、使う範囲。"""

        _fields_ = [
            ("Basic", Basic),
            ("IoInfo", ctypes.c_byte * 48),
            ("ProcessMemoryLimit", ctypes.c_size_t),
            ("JobMemoryLimit", ctypes.c_size_t),
            ("PeakProcessMemoryUsed", ctypes.c_size_t),
            ("PeakJobMemoryUsed", ctypes.c_size_t),
        ]

    job = kernel.CreateJobObjectW(None, None)
    if not job:
        return None
    info = Extended()
    info.Basic.LimitFlags = 0x2000
    kernel.SetInformationJobObject.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_uint32,
    ]
    kernel.SetInformationJobObject.restype = ctypes.c_int
    if not kernel.SetInformationJobObject(job, 9, ctypes.byref(info), ctypes.sizeof(info)):
        kernel.CloseHandle(job)
        return None
    return job


PIN = "48b10fa505aeb51fbd127fc60a5c660040e823b7"
ASSETS = {
    "person_detection_mediapipe_2023mar.onnx": (
        "person_detection_mediapipe",
        "47fd5599d6fa17608f03e0eb0ae230baa6e597d7e8a2c8199fe00abea55a701f",
        11990159,
    ),
    "pose_estimation_mediapipe_2023mar.onnx": (
        "pose_estimation_mediapipe",
        "9d89c599319a18fb7d2e28451a883476164543182bafca5f09eb2cf767ed2f3f",
        5557238,
    ),
    "handpose_estimation_mediapipe_2023feb.onnx": (
        "handpose_estimation_mediapipe",
        "db0898ae717b76b075d9bf563af315b29562e11f8df5027a1ef07b02bef6d81c",
        4099621,
    ),
}


def log(level, message):
    print(f"{level}: {message}", flush=True)


def checksum(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(256 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def valid(path, digest, size):
    return path.is_file() and path.stat().st_size == size and checksum(path) == digest


def prepare_models(root):
    """Download into unique partials. Never remove a previously installed file on a transfer error."""
    root = Path(root)
    dest = root / "models"
    dest.mkdir(parents=True, exist_ok=True)
    records = {}
    for i, (name, (folder, digest, nbytes)) in enumerate(ASSETS.items(), start=2):
        path = dest / name
        url = (
            f"https://media.githubusercontent.com/media/opencv/opencv_zoo/{PIN}/models/{folder}/{name}"
        )
        print(f"PROGRESS: {i}/4  {name}", flush=True)
        if not valid(path, digest, nbytes):
            temp = None
            try:
                with tempfile.NamedTemporaryFile(dir=dest, delete=False) as output:
                    temp = Path(output.name)
                    with urllib.request.urlopen(url, timeout=60) as reply:
                        total = 0
                        for block in iter(lambda: reply.read(256 * 1024), b""):
                            total += len(block)
                            if total > nbytes:
                                raise ValueError(f"size mismatch: {name}")
                            output.write(block)
                if not valid(temp, digest, nbytes):
                    raise ValueError(f"size or digest mismatch: {name}")
                temp.replace(path)
            finally:
                if temp is not None:
                    temp.unlink(missing_ok=True)
        records[name] = {"sha256": digest, "bytes": nbytes, "url": url, "license": "Apache-2.0"}
    shutil.copyfile(Path(__file__).with_name("MODEL-LICENSE.txt"), root / "MODEL-LICENSE.txt")
    data = {"version": 5, "opencv_zoo_revision": PIN, "files": records}
    with tempfile.NamedTemporaryFile(dir=root, mode="w", encoding="utf-8", delete=False) as fp:
        json.dump(data, fp, indent=2)
        tmp_path = Path(fp.name)
    tmp_path.replace(root / "manifest.json")


def verify(explicit_dir):
    root = model_dir(explicit_dir)
    try:
        data = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
        if (
            not isinstance(data, dict)
            or data.get("version") != 5
            or data.get("opencv_zoo_revision") != PIN
        ):
            return False, "model_manifest_version"
        records = data.get("files")
        if not isinstance(records, dict) or set(records) != set(ASSETS):
            return False, "model_missing"
        for name, (_folder, digest, size) in ASSETS.items():
            if (
                not isinstance(records[name], dict)
                or records[name].get("sha256") != digest
                or not valid(root / "models" / name, digest, size)
            ):
                return False, "model_corrupt"
    except (OSError, ValueError, TypeError):
        return False, "model_missing"
    return True, "ready"


def relaunch_if_needed():
    if os.name != "nt" or "--install" not in sys.argv:
        return None
    target = venv_python()
    if not target.exists():
        minor, base = base_python()
        if base is None and version_supported():
            base = Path(sys.executable)
            minor = sys.version_info.minor
        if base is None:
            raise RuntimeError("Python 3.10–3.14 x64 is required")
        target = venv_python_for(minor)
        subprocess.run([str(base), "-m", "venv", str(target.parent.parent)], check=True)
    if os.path.normcase(str(target.resolve())) == os.path.normcase(str(Path(sys.executable).resolve())):
        return None
    env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    return run_attached([str(target), *sys.argv], env)


def install(explicit_dir):
    if sys.prefix == sys.base_prefix or (
        os.name == "nt" and not _inside(Path(sys.executable), python_root())
    ):
        raise RuntimeError("install requires a dedicated virtual environment")
    print("PROGRESS: 1/4  Pythonランタイム", flush=True)
    subprocess.run(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "-r",
            str(Path(__file__).with_name("requirements.txt")),
        ],
        check=True,
    )
    prepare_models(model_dir(explicit_dir))
    ok, reason = verify(explicit_dir)
    if not ok:
        raise RuntimeError(reason)
    print("PROGRESS: 4/4  完了 (100%)", flush=True)
    return 0
