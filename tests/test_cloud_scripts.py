import json
import os
import pathlib
import stat
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
SHELL_SCRIPTS = (
    "download_hdf5.sh",
    "download_lila.sh",
    "r2_sync.sh",
    "sftp_to_r2.sh",
    "bootstrap_cloud.sh",
    "run_cloud_v7.sh",
    "setup_cloud.sh",
)


def _run(
    args: list[str], env: dict[str, str] | None = None
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        args,
        cwd=ROOT,
        env=env,
        text=True,
        capture_output=True,
        check=False,
    )


def _fake_rclone(tmp_path: pathlib.Path, remote_files: list[str]) -> tuple:
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir(parents=True, exist_ok=True)
    capture = tmp_path / "rclone_call.json"
    fake_rclone = fake_bin / "rclone"
    fake_rclone.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        f"out = pathlib.Path({str(capture)!r})\n"
        "if sys.argv[1:] == ['--version']:\n"
        "    print('rclone v1.76.0')\n"
        "    raise SystemExit(0)\n"
        "env = {k: v for k, v in os.environ.items() "
        "if k.startswith('RCLONE_CONFIG_R2_')}\n"
        "out.write_text(json.dumps({'argv': sys.argv[1:], 'env': env}))\n"
        "if sys.argv[1:] and sys.argv[1] == 'lsf':\n"
        f"    for line in {remote_files!r}:\n"
        "        print(line)\n"
    )
    fake_rclone.chmod(fake_rclone.stat().st_mode | stat.S_IXUSR)

    env_file = tmp_path / ".env.cloud"
    env_file.write_text(
        "R2_ACCOUNT_ID=acct123\n"
        "R2_ACCESS_KEY_ID=key123\n"
        "R2_SECRET_ACCESS_KEY=sec456\n"
        "R2_BUCKET=tvac-test\n"
    )
    env = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "R2_ENV_FILE": str(env_file),
    }
    return fake_bin, capture, env


def test_shell_scripts_are_executable_and_valid_bash():
    for name in SHELL_SCRIPTS:
        path = SCRIPTS / name
        assert path.is_file(), f"missing {path}"
        assert os.access(path, os.X_OK), f"{name} is not executable"
        res = _run(["bash", "-n", str(path)])
        assert res.returncode == 0, f"{name}: {res.stderr}"


def test_cloud_scripts_help_flags():
    for name in (
        "download_lila.sh",
        "r2_sync.sh",
        "sftp_to_r2.sh",
        "bootstrap_cloud.sh",
        "run_cloud_v7.sh",
        "setup_cloud.sh",
    ):
        res = _run([str(SCRIPTS / name), "--help"])
        assert res.returncode == 0, f"{name} --help: {res.stderr}"
        assert "Usage:" in res.stdout


def test_r2_sync_configures_ephemeral_rclone_and_excludes_memmaps(tmp_path):
    fake_bin, capture, env = _fake_rclone(tmp_path, [])
    runs_dir = tmp_path / "runs"
    runs_dir.mkdir()

    push = _run(
        [str(SCRIPTS / "r2_sync.sh"), "push-runs", str(runs_dir), "v7"], env
    )
    assert push.returncode == 0, push.stderr
    call = json.loads(capture.read_text())
    argv = call["argv"]
    assert argv[:3] == ["copy", "--config", "/dev/null"]
    assert "--copy-links" in argv
    assert "tubes.npy" in argv and "crops.npy" in argv
    assert argv[-2:] == [str(runs_dir), "r2:tvac-test/v7"]
    assert call["env"] == {
        "RCLONE_CONFIG_R2_TYPE": "s3",
        "RCLONE_CONFIG_R2_PROVIDER": "Cloudflare",
        "RCLONE_CONFIG_R2_ACCESS_KEY_ID": "key123",
        "RCLONE_CONFIG_R2_SECRET_ACCESS_KEY": "sec456",
        "RCLONE_CONFIG_R2_ENDPOINT": (
            "https://acct123.r2.cloudflarestorage.com"
        ),
        "RCLONE_CONFIG_R2_ACL": "private",
        "RCLONE_CONFIG_R2_NO_CHECK_BUCKET": "true",
    }

    pull = _run(
        [str(SCRIPTS / "r2_sync.sh"), "pull-runs", str(tmp_path / "dst")], env
    )
    assert pull.returncode == 0, pull.stderr
    pull_argv = json.loads(capture.read_text())["argv"]
    assert pull_argv[-2:] == ["r2:tvac-test/runs", str(tmp_path / "dst")]

    bad_env = {
        "PATH": f"{fake_bin}:{os.environ['PATH']}",
        "R2_ENV_FILE": str(tmp_path / "missing.env"),
    }
    bad = _run(
        [str(SCRIPTS / "r2_sync.sh"), "push-runs", str(runs_dir)], bad_env
    )
    assert bad.returncode != 0
    assert "missing required R2 settings" in bad.stderr


def test_r2_verify_run_modes_and_terminate_guard(tmp_path):
    _, _, ok_env = _fake_rclone(
        tmp_path,
        [
            "ft2.pt",
            "ft2_val_probs.npz",
            "ft2_test_probs.npz",
            "ft2_preds.parquet",
            "ft2_scores.json",
            "figures/metrics_breakdown.json",
            "figures/scoreboard_precision_recall_f1.webp",
        ],
    )
    res_ok = _run(
        [str(SCRIPTS / "r2_sync.sh"), "verify-run", "v7_s0", "ft2"], ok_env
    )
    assert res_ok.returncode == 0, res_ok.stderr
    assert "verified r2:tvac-test/runs/v7_s0" in res_ok.stdout

    _, _, ens_env = _fake_rclone(
        tmp_path / "ens",
        [
            "ft2_val_probs.npz",
            "ft2_test_probs.npz",
            "ft2_preds.parquet",
            "ft2_scores.json",
            "figures/metrics_breakdown.json",
            "figures/scoreboard_precision_recall_f1.webp",
        ],
    )
    res_ens = _run(
        [
            str(SCRIPTS / "r2_sync.sh"),
            "verify-run",
            "v7_ens",
            "ft2",
            "--ensemble",
        ],
        ens_env,
    )
    assert res_ens.returncode == 0, res_ens.stderr

    _, _, miss_env = _fake_rclone(
        tmp_path / "miss", ["ft2_val_probs.npz", "ft2_test_probs.npz"]
    )
    res_miss = _run(
        [str(SCRIPTS / "r2_sync.sh"), "verify-run", "v7_s1", "ft2"], miss_env
    )
    assert res_miss.returncode != 0
    assert "ft2.pt" in res_miss.stderr
    assert "figures/scoreboard_precision_recall_f1.webp" in res_miss.stderr

    res_guard = _run([str(SCRIPTS / "run_cloud_v7.sh"), "--terminate-pod"])
    assert res_guard.returncode == 2
    assert "--terminate-pod requires --sync-r2" in res_guard.stderr

    res_help = _run([str(SCRIPTS / "run_cloud_v7.sh"), "--help"])
    assert res_help.returncode == 0
    assert "{single,1,2,all}" in res_help.stdout
    assert "--objective" in res_help.stdout

    res_check = _run([str(SCRIPTS / "r2_sync.sh"), "check"], ok_env)
    assert res_check.returncode == 0, res_check.stderr
    assert "verified R2 read/write" in res_check.stdout


def test_setup_cloud_prompts_for_missing_keys(tmp_path):
    fake_bin, _, base_env = _fake_rclone(tmp_path, [])
    rp_state = tmp_path / "rp_key.txt"
    rp_capture = tmp_path / "rp_calls.json"
    fake_rp = fake_bin / "runpodctl"
    fake_rp.write_text(
        f"#!{sys.executable}\n"
        "import json, os, pathlib, sys\n"
        f"state = pathlib.Path({str(rp_state)!r})\n"
        f"cap = pathlib.Path({str(rp_capture)!r})\n"
        "calls = json.loads(cap.read_text()) if cap.is_file() else []\n"
        "calls.append({'argv': sys.argv[1:], "
        "'has_env_key': 'RUNPOD_API_KEY' in os.environ})\n"
        "cap.write_text(json.dumps(calls))\n"
        "args = sys.argv[1:]\n"
        "if args[:2] == ['config', '--apiKey']:\n"
        "    state.write_text(args[2])\n"
        "    raise SystemExit(0)\n"
        "if args[:2] == ['get', 'pod']:\n"
        "    ok = state.is_file() and state.read_text() == 'rpa_secret_123'\n"
        "    raise SystemExit(0 if ok else 1)\n"
    )
    fake_rp.chmod(fake_rp.stat().st_mode | stat.S_IXUSR)

    env_file = tmp_path / "fresh.env"
    runs_dir = tmp_path / "runs"
    env = {
        "PATH": base_env["PATH"],
        "R2_ENV_FILE": str(env_file),
        "R2_SKIP_RCLONE_INSTALL": "1",
        "RUNPOD_API_KEY": "restricted_env_token",
        "RUNPOD_POD_ID": "pod123",
    }
    res = subprocess.run(
        [
            str(SCRIPTS / "setup_cloud.sh"),
            "--no-launch",
            "--runs",
            str(runs_dir),
        ],
        cwd=ROOT,
        env=env,
        input="acct999\nkey999\nsec999\ntvac-bkt\nrpa_secret_123\n",
        text=True,
        capture_output=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr + res.stdout
    assert env_file.is_file()
    assert (env_file.stat().st_mode & 0o777) == 0o600
    assert env_file.read_text() == (
        "R2_ACCOUNT_ID=acct999\n"
        "R2_ACCESS_KEY_ID=key999\n"
        "R2_SECRET_ACCESS_KEY=sec999\n"
        "R2_BUCKET=tvac-bkt\n"
    )
    calls = json.loads(rp_capture.read_text())
    assert any(
        c["argv"] == ["config", "--apiKey", "rpa_secret_123"]
        and not c["has_env_key"]
        for c in calls
    )
