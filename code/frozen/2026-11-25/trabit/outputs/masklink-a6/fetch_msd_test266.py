"""Fetch the official Task01 test members and their dataset manifest."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import tarfile
from time import sleep
from urllib.request import Request, urlopen

URL = 'https://msd-for-monai.s3.us-west-2.amazonaws.com/Task01_BrainTumour.tar'
ROOT = Path('D:/chenye/data/MSD-Task01')
ETAG = '"dfd1b5a5df62dadb48cad3d347148c70-907"'
TOTAL = 7608266240
TEST_OFFSET = 4753808896
CHUNK = 32 * 1024 * 1024


def fetch(start, end, path):
    expected = end - start
    if path.is_file() and path.stat().st_size == expected:
        return path
    temporary = path.with_suffix('.part')
    for attempt in range(5):
        try:
            request = Request(URL, headers={'Range': f'bytes={start}-{end-1}', 'If-Match': ETAG})
            with urlopen(request, timeout=45) as response, temporary.open('wb') as output:
                if (response.status != 206 or response.headers.get('ETag') != ETAG
                        or response.headers.get('Content-Range') != f'bytes {start}-{end-1}/{TOTAL}'):
                    raise ValueError('Unexpected archive response')
                while block := response.read(1024 * 1024):
                    output.write(block)
            if temporary.stat().st_size != expected:
                raise ValueError('Incomplete archive range')
            temporary.replace(path)
            return path
        except (OSError, ValueError):
            if attempt == 4:
                raise
            sleep(2 ** attempt)


def extract_prefix(segments, expected):
    import io
    class Reader:
        def __init__(self):
            self.remaining = iter(segments)
            self.current = io.BytesIO()

        def read(self, length):
            data = self.current.read(length)
            if len(data) == length:
                return data
            parts = [data]
            left = length - len(data)
            while left and (path := next(self.remaining, None)) is not None:
                self.current.close()
                self.current = path.open('rb')
                data = self.current.read(left)
                parts.append(data)
                left -= len(data)
            return b''.join(parts)

    directory = ROOT / 'imagesTs'
    directory.mkdir(exist_ok=True)
    found = set()
    source = Reader()
    try:
        with tarfile.open(fileobj=source, mode='r|') as archive:
            for member in archive:
                path = Path(member.name)
                if path.parent.name == 'imagesTs' and path.name.startswith('._'):
                    continue
                if path.parent.name != 'imagesTs' or not member.isfile():
                    if found:
                        break
                    continue
                if path.name not in expected or path.name in found:
                    raise ValueError(f'Unexpected test member {member.name}')
                found.add(path.name)
                destination = directory / path.name
                if not destination.exists() or destination.stat().st_size != member.size:
                    import shutil
                    temporary = destination.with_suffix('.part')
                    with archive.extractfile(member) as data, temporary.open('wb') as output:
                        shutil.copyfileobj(data, output)
                    if temporary.stat().st_size != member.size:
                        raise ValueError(f'Incomplete test member {member.name}')
                    temporary.replace(destination)
                if len(found) % 25 == 0 or found == expected:
                    print('staged', len(found), flush=True)
                if found == expected:
                    break
    finally:
        source.current.close()
    if found != expected:
        raise ValueError(f'Archive did not contain all test members: {expected - found}')


def main():
    import json
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers', type=int, default=10)
    options = parser.parse_args()
    ROOT.mkdir(parents=True, exist_ok=True)
    chunks = ROOT / 'ranges'
    chunks.mkdir(exist_ok=True)
    prefix = fetch(0, 48640, chunks / 'prefix.bytes')
    with prefix.open('rb') as stream:
        stream.seek(1536)
        data = stream.read(46231)
    metadata = json.loads(data)
    expected = {Path(name).name for name in metadata['test']}
    if len(expected) != metadata['numTest'] or metadata['numTest'] != 266:
        raise ValueError('Unexpected official test list')
    (ROOT / 'dataset.json').write_bytes(data)
    ranges = [(start, min(start + CHUNK, TOTAL), chunks / f'{start}.bytes')
              for start in range(TEST_OFFSET, TOTAL, CHUNK)]
    with ThreadPoolExecutor(max_workers=options.workers) as pool:
        jobs = [pool.submit(fetch, *interval) for interval in ranges]
        extract_prefix((job.result() for job in jobs), expected)
    print('TEST266 files ready', flush=True)


if __name__ == '__main__':
    main()
