from concurrent.futures import ThreadPoolExecutor
from hashlib import md5
from pathlib import Path
import shutil
import ssl
import sys
import time
from urllib.error import HTTPError
from urllib.request import HTTPSHandler, ProxyHandler, Request, build_opener


FILES = {
    "Train": (890771694, "df21053002a1cc86df918a87da3b2c19"),
    "Test": (1091803676, "da6efc17118d7375654ab268473a5555"),
}
BLOCK_SIZE = 256 * 1024
SEGMENT_SIZE = 32 * 1024 * 1024
ROOT = Path(__file__).resolve().parent.parent


def download_segment(proxy, url, segment_dir, start, end, total):
    part = segment_dir / f"{start:012d}.part"
    required = end - start + 1
    opener = build_opener(ProxyHandler({"https": proxy}), HTTPSHandler(context=ssl.create_default_context()))
    for attempt in range(8):
        existing = part.stat().st_size if part.exists() else 0
        if existing == required:
            return part
        offset = start + existing
        request = Request(url, headers={"Range": f"bytes={offset}-{end}", "Accept-Encoding": "identity"})
        expected_range = f"bytes {offset}-{end}/{total}"
        try:
            with opener.open(request, timeout=40) as response:
                received_range = response.headers.get("Content-Range")
                if response.status != 206 or received_range != expected_range:
                    raise OSError(f"HTTP {response.status} returned range {received_range} for {expected_range}")
                with part.open("ab") as stream:
                    remaining = end - offset + 1
                    while remaining:
                        block = response.read(min(BLOCK_SIZE, remaining))
                        if not block:
                            raise OSError(f"Incomplete range {expected_range}")
                        stream.write(block)
                        remaining -= len(block)
            return part
        except (OSError, HTTPError) as error:
            print(f"Range {offset}-{end}, attempt {attempt + 1}: {error}", flush=True)
            if attempt == 7:
                raise
            retry_after = error.headers.get("Retry-After", "") if isinstance(error, HTTPError) else ""
            time.sleep(min(60, int(retry_after)) if retry_after.isdecimal() else min(30, (attempt + 1) * 3))


def main():
    kind, proxy = sys.argv[1:]
    size, checksum = FILES[kind]
    filename = f"CHAOS_{kind}_Sets.zip"
    url = f"https://zenodo.org/records/3431873/files/{filename}?download=1"
    segment_dir = ROOT / "work" / f"zenodo-{kind.lower()}"
    segment_dir.mkdir(exist_ok=True)
    output = ROOT / "outputs" / filename
    assembled = ROOT / "work" / f"{filename}.assembled"
    if not output.exists():
        ranges = [(start, min(start + SEGMENT_SIZE, size) - 1) for start in range(0, size, SEGMENT_SIZE)]
        with ThreadPoolExecutor(max_workers=6) as pool:
            jobs = [pool.submit(download_segment, proxy, url, segment_dir, start, end, size) for start, end in ranges]
            segments = [job.result() for job in jobs]
        with assembled.open("wb") as stream:
            for part in segments:
                with part.open("rb") as source:
                    shutil.copyfileobj(source, stream, 1024 * 1024)
        candidate = assembled
    else:
        candidate = output

    digest = md5(usedforsecurity=False)
    with candidate.open("rb") as stream:
        while block := stream.read(4 * 1024 * 1024):
            digest.update(block)
    if candidate.stat().st_size != size or digest.hexdigest() != checksum:
        raise ValueError(f"{filename} differs from Zenodo metadata")
    if candidate == assembled:
        assembled.replace(output)
        for part in segments:
            part.unlink()
        segment_dir.rmdir()
    print(f"{filename}: verified {size} bytes, MD5 {checksum}", flush=True)


if __name__ == "__main__":
    main()
