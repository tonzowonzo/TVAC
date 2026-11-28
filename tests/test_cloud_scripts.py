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
    "bootstrap_cloud.sh",
    "run_cloud_v7.sh",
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
        "bootstrap_cloud.sh",
        "run_cloud_v7.sh",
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
