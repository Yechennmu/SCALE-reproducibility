"""Apply the frozen three-case MaskLink pilot to every official TRABIT test volume."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import evaluate as pilot


RESULTS = pilot.HERE / 'official-results.json'
PROTOCOL = pilot.HERE / 'official-protocol.json'
PREVIOUS = pilot.ROOT / 'work/trabit-m2-tuning/test'
SCRATCH = pilot.SCRATCH / 'official'
METHODS = ('masklink', 'jpegxl', 'previous')


def initialize_official_worker():
    pilot.ORIGINAL = PREVIOUS
    pilot.SCRATCH = SCRATCH
    pilot.initialize()


def get_inputs(jobs):
    split_path = pilot.CACHE / 'split.json'
    split = pilot.read_json(split_path)
    frozen = pilot.read_json(pilot.HERE / 'protocol.json')
    profile = pilot.read_json(pilot.TRAINED / 'selected-profile.json')
    previous_report = pilot.TRAINED / 'test-results.json'
    previous = pilot.read_json(previous_report)
    manifest = pilot.read_json(pilot.CACHE / 'test-data.json')
    scans = split['test']
    if (len(scans) != 30 or len(set(scans)) != len(scans)
            or set(scans) & (set(split['train']) | set(split['validation']))
            or {int(scan) for scan in manifest} != set(scans)):
        raise ValueError('Official split or voxel manifest differs from the 30 test scans')
    if (set(frozen['cases']) - set(split['validation']) or profile != frozen['profile']
            or pilot.digest(split_path.read_bytes()) != frozen['split_sha256']):
        raise ValueError('Pilot method or original split changed')
    checkpoint = pilot.TRAINED / profile['checkpoint']
    if pilot.digest(checkpoint.read_bytes()) != profile['checkpoint_sha256']:
        raise ValueError('Pilot checkpoint changed')
    for name, expected in frozen['scripts'].items():
        if pilot.digest((pilot.HERE / name).read_bytes()) != expected:
            raise ValueError(f'Pilot source differs for {name}')
    runtime = pilot.read_json(pilot.HERE.parent / 'trabit-m2-search/source-manifest.json')
    for name, expected in runtime['codec_files'].items():
        if pilot.digest((pilot.CODEC / name).read_bytes()) != expected:
            raise ValueError(f'Underlying codec differs for {name}')
    modules = pilot.HERE.parent / 'trabit-m2-search'
    for name in ('slice_codec.py', 'entropy_geometry.py', 'residual_coding.py'):
        if pilot.digest((modules / name).read_bytes()) != runtime['scripts'][name]:
            raise ValueError(f'TRABIT codec adapter differs for {name}')
    reference = {row['scan_id']: row for row in previous['cases']}
    if set(reference) != set(scans):
        raise ValueError('Previous baseline report has different test IDs')
    prior_files = {}
    for scan in scans:
        row = reference[scan]
        stream = PREVIOUS / f'{scan:08d}-interval-0.tm2'
        if (row['input_sha256'] != manifest[str(scan)]['voxels_zyx_sha256']
                or not row['streams']['0']['full_exact']
                or stream.stat().st_size != row['streams']['0']['bytes']):
            raise ValueError(f'Previous baseline verification differs for scan {scan}')
        prior_files[str(scan)] = pilot.digest(stream.read_bytes())
    protocol = dict(partition='official_test', scans=scans, source_split_sha256=frozen['split_sha256'],
                    pilot_protocol_sha256=pilot.digest((pilot.HERE / 'protocol.json').read_bytes()),
                    checkpoint_sha256=profile['checkpoint_sha256'], frozen_pilot_scripts=frozen['scripts'],
                    previous_report_sha256=pilot.digest(previous_report.read_bytes()),
                    previous_stream_sha256=prior_files, runner_sha256=pilot.digest(Path(__file__).read_bytes()),
                    worker_processes=jobs, torch_threads_per_worker=frozen['torch_threads'],
                    run_extent='complete native int16 volumes', target_bpv=2.0)
    if PROTOCOL.exists() and pilot.read_json(PROTOCOL) != protocol:
        raise ValueError('Official protocol differs from the recorded run')
    pilot.save_json(PROTOCOL, protocol)
    return scans, manifest, profile, prior_files


def summarize(rows, profile):
    voxels = sum(row['voxels'] for row in rows)
    total_slices = sum(row['shape'][0] for row in rows)
    checkpoint = (pilot.TRAINED / profile['checkpoint']).stat().st_size
    library = (pilot.HERE / 'ixi_entropy_opt.dll').stat().st_size
    shared_bytes = dict(masklink=checkpoint+library, jpegxl=0, previous=checkpoint)
    summary = {}
    for label in METHODS:
        values = [row['methods'][label] for row in rows]
        if not all(row['exact'] for row in values):
            raise ValueError(f'{label} reconstruction mismatch')
        total = sum(row['bytes'] for row in values)
        combined = total + shared_bytes[label]
        encode_seconds = sum(row['encode_seconds'] for row in values) if label != 'previous' else None
        decode_seconds = sum(row['decode_seconds'] for row in values)
        summary[label] = dict(bytes=total, bpv=8*total/voxels, bytes_with_resources=combined,
                              bpv_with_resources=8*combined/voxels, verified_volumes=len(values),
                              encode_seconds=encode_seconds, decode_seconds=decode_seconds,
                              encode_ms_per_slice=None if encode_seconds is None else 1000*encode_seconds/total_slices,
                              decode_ms_per_slice=1000*decode_seconds/total_slices)

    masklink = summary['masklink']
    for label in ('jpegxl', 'previous'):
        baseline = summary[label]
        masklink[f'saving_bytes_vs_{label}'] = baseline['bytes'] - masklink['bytes']
        masklink[f'saving_percent_vs_{label}'] = 100 * (1 - masklink['bytes']/baseline['bytes'])
        masklink[f'saving_with_resources_bytes_vs_{label}'] = baseline['bytes_with_resources'] - masklink['bytes_with_resources']
        masklink[f'saving_with_resources_percent_vs_{label}'] = 100 * (
            1 - masklink['bytes_with_resources']/baseline['bytes_with_resources'])
        masklink[f'volumes_smaller_than_{label}'] = sum(
            row['methods']['masklink']['bytes'] < row['methods'][label]['bytes'] for row in rows)
    masklink['volumes_below_2_bpv'] = sum(row['methods']['masklink']['bpv'] < 2.0 for row in rows)
    masklink['below_2_bpv'] = masklink['bpv'] < 2.0
    masklink['below_2_bpv_with_resources'] = masklink['bpv_with_resources'] < 2.0
    summary['previous_brotli_bytes'] = sum(row['previous_brotli_bytes'] for row in rows)
    return dict(volumes=len(rows), voxels=voxels, slices=total_slices, summary=summary,
                shared_resources=dict(checkpoint_bytes=checkpoint, arithmetic_dll_bytes=library))


def run(jobs):
    scans, manifest, profile, prior_files = get_inputs(jobs)
    protocol_hash = pilot.digest(PROTOCOL.read_bytes())
    rows = []
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize_official_worker) as pool:
        futures = {pool.submit(pilot.evaluate_case, scan, manifest[str(scan)]['voxels_zyx_sha256'],
                               profile, protocol_hash): scan for scan in scans}
        for future in as_completed(futures):
            scan = futures[future]
            try:
                row = future.result()
            except Exception as error:
                print(f'Scan {scan} failed: {error}', flush=True)
                if getattr(error, 'stderr', None):
                    print(error.stderr, flush=True)
                raise
            if row['methods']['previous']['sha256'] != prior_files[str(scan)]:
                raise ValueError(f'Previous baseline bytes changed for scan {scan}')
            rows.append(row)
            print(f'Verified {len(rows)}/{len(scans)} scans', flush=True)
    rows.sort(key=lambda row: row['scan_id'])
    data = summarize(rows, profile)
    data.update(protocol_sha256=protocol_hash, cases=rows)
    pilot.save_json(RESULTS, data)
    print(data['summary'], flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--jobs', type=int, default=7)
    run(parser.parse_args().jobs)
