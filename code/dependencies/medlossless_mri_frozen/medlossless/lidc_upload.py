"""Relay the completed local LIDC-IDRI download to the server with OpenSSH."""

import argparse
from base64 import b64encode
import json
from pathlib import Path, PurePosixPath
from shlex import quote
import subprocess
from time import sleep

from .lidc_split import read_csv
from .lidc_transfer import file_sha256, freeze_selection, selection


SSH_OPTIONS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=20", "-o", "ServerAliveInterval=20",
               "-o", "ServerAliveCountMax=3"]


def verified_archives(run, archives):
    """Require the completed frozen train/val batch and verify local archive hashes again."""
    plan = selection(run)
    freeze_selection(run, plan)
    summary = json.loads((run / "download_summary.json").read_bytes())
    manifest = read_csv(run / "download_manifest.csv")
    if len(manifest) != len(plan) or summary["attempted_series"] != len(plan):
        raise ValueError("download did not complete the full allowlist; not uploading")
    failed = set()
    result = []
    for chosen, record in zip(plan, manifest, strict=True):
        if any(chosen[key] != record[key] for key in ("PatientID", "split", "SeriesInstanceUID")):
            raise ValueError("download manifest differs from the frozen allowlist; not uploading")
        if record["status"] == "failed":
            failed.add(record["PatientID"])
            continue
        if record["status"] != "ok" or int(record["file_count"]) != chosen["ImageCount"]:
            raise ValueError("download manifest has an unverified series")
        path = archives / f"{record['SeriesInstanceUID']}.zip"
        if path.stat().st_size != int(record["archive_bytes"]) or file_sha256(path) != record["archive_sha256"]:
            raise ValueError(f"local archive size or hash mismatch: {path.name}")
        result.append(path)
    if 5 * len(failed) > len({chosen["PatientID"] for chosen in plan}):
        raise ValueError("download patient failure threshold exceeded; not uploading")
    return result


def _remote(host, script, capture=False):
    payload = b64encode(script.encode("utf-8")).decode("ascii")
    return subprocess.run(["ssh", *SSH_OPTIONS, host, f"printf %s {payload} | base64 -d | bash"],
                          check=True, text=True, capture_output=capture, timeout=120).stdout


def transfer_commands(incoming, archives, sizes):
    """Resume interrupted files, promote finished files, and reject unexpected sizes."""
    commands = [f'cd "{incoming}"']
    for path in archives:
        name = path.name
        size = path.stat().st_size
        partial = f"{name}.part"
        if name in sizes:
            if sizes[name] != size:
                raise ValueError(f"wrong size for a previously uploaded archive: {name}")
            continue
        if sizes.get(partial, 0) > size:
            raise ValueError(f"wrong size for a partial upload: {name}")
        if sizes.get(partial) != size:
            local_path = path.resolve().as_posix().replace('"', '\\"')
            verb = "reput" if partial in sizes else "put"
            commands.append(f'{verb} "{local_path}" "{partial}"')
        commands.append(f'rename "{partial}" "{name}"')
    return commands


def upload(run, archives, host, remote_run, remote_data, remote_python, session):
    """Transfer verified ZIPs, then launch the server ingest and regression in tmux."""
    paths = verified_archives(run, archives)
    incoming = remote_run / "incoming"
    print(f"Local download verified: uploading {len(paths)} archives", flush=True)
    for attempt in range(1, 7):
        try:
            listing = _remote(host, f"find {quote(str(incoming))} -maxdepth 1 -type f -printf '%f %s\\n'\n",
                              capture=True)
            sizes = {filename: int(size) for filename, size in (line.split() for line in listing.splitlines())}
            commands = transfer_commands(incoming, paths, sizes)
            for name in ("download_manifest.csv", "download_summary.json"):
                local_path = (run / name).resolve().as_posix().replace('"', '\\"')
                commands.append(f'put "{local_path}" "{remote_run / name}"')
            subprocess.run(["sftp", *SSH_OPTIONS, "-B", "131072", "-b", "-", host], check=True,
                           input=("\n".join(commands) + "\n").encode("utf-8"))
            args = [str(remote_python), "-u", "-m", "medlossless.lidc_transfer", "ingest",
                    "--run-dir", str(remote_run), "--archives", str(incoming), "--data-root", str(remote_data)]
            ingest = " ".join(quote(arg) for arg in args)
            regress = f"{quote(str(remote_python))} -m pytest tests_medlossless -q"
            job = (f"cd {quote(str(remote_run / 'repo'))} && "
                   f"export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 && "
                   f"{ingest} && {regress}")
            log_path = quote(str(remote_run / "stage2_ingest.log"))
            exit_path = quote(str(remote_run / "stage2.exit"))
            job = f"({job}) > {log_path} 2>&1; rc=$?; printf '%s\\n' \"$rc\" > {exit_path}; exit \"$rc\""
            quoted_session = quote(session)
            _remote(host, f"set -eu\nif [ -f {exit_path} ]; then cat {exit_path}; "
                          f"elif tmux list-windows -t {quoted_session} -F '#W' | grep -Fxq ingest; then :; "
                          f"else tmux new-window -d -t {quoted_session} -n ingest {quote(job)}; fi\n")
            print(f"Upload complete; server ingest/regression log: {remote_run / 'stage2_ingest.log'}", flush=True)
            return
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as error:
            if error.stderr:
                print(error.stderr, flush=True)
            if attempt == 6:
                raise
            print(f"SSH/SFTP attempt {attempt} failed, resuming in {15 * attempt} seconds: {error}", flush=True)
            sleep(15 * attempt)


def main():
    """Upload an already completed local download, using the existing SSH alias."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--archives", required=True, type=Path)
    parser.add_argument("--host", required=True)
    parser.add_argument("--remote-run", required=True, type=PurePosixPath)
    parser.add_argument("--remote-data", required=True, type=PurePosixPath)
    parser.add_argument("--remote-python", required=True, type=PurePosixPath)
    parser.add_argument("--tmux-session", required=True)
    args = parser.parse_args()
    upload(args.run_dir, args.archives, args.host, args.remote_run, args.remote_data,
           args.remote_python, args.tmux_session)


if __name__ == "__main__":
    main()
