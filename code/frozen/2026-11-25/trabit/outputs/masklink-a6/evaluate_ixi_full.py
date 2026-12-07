"""Evaluate the frozen A6 release on the complete IXI test split."""
import argparse
import csv
import io

from codec_a6 import HERE, RELEASE, atomic_data, digest, impl, presets, read, write
from evaluate_pilot import proof_path, run, volume_id


def lock_full():
    presets()
    release_sha = digest(RELEASE)
    domain = impl.domain
    expected = [tuple(slot) for slot in
                read(impl.DOMAINS / 'frozen-test-protocol.json')['datasets']['ixi']['test']]
    cases = domain.partitions()['ixi']['test']
    paired = {(case, mode) for case in cases for mode in domain.MODES['ixi']}
    if (expected != domain.jobs('ixi', 'test') or len(set(expected)) != 234
            or len(expected) != 234 or len(paired) != 232):
        raise ValueError('IXI frozen full test coverage differs')

    baselines = [row for row in read(impl.DOMAINS / 'test-volumes.json')
                 if row['dataset'] == 'ixi']
    baseline_by_slot = {(row['dataset'], row['case'], row['mode']): row for row in baselines}
    if len(baselines) != len(expected) or set(baseline_by_slot) != set(expected):
        raise ValueError('IXI baseline coverage differs')

    pilot = read(HERE / 'pilot-manifest.json')
    reused = {volume_id(job): job for job in pilot['volumes'] if job['dataset'] == 'ixi'}
    if (pilot['release_sha256'] != release_sha or len(reused) != 6
            or any(slot[1:] not in paired for slot in reused)):
        raise ValueError('IXI pilot and full evaluation use different evidence')

    tasks = []
    for dataset, case, mode in expected:
        slot = dataset, case, mode
        old = baseline_by_slot[slot]
        if not old['exact']:
            raise ValueError(f'Unverified IXI baseline for {case}/{mode}')
        job = dict(dataset=dataset, case=case, modality=mode, sha256=old['source_sha'],
                   voxels=old['voxels'], original_bytes=old['bytes'], jpegxl_bytes=old['jpegxl'])
        if slot in reused:
            if reused[slot] != job:
                raise ValueError(f'IXI pilot pairing differs for {case}/{mode}')
        else:
            job['scope'] = 'ixi-full'
        tasks.append(job)

    old_summary = read(impl.DOMAINS / 'test-summary.json')['ixi']
    groups = dict(paired=[job for job in tasks if job['case'] in cases],
                  standalone=[job for job in tasks if job['case'] not in cases],
                  summary=tasks)
    for group, jobs in groups.items():
        totals = tuple(sum(job[key] for job in jobs)
                       for key in ('voxels', 'original_bytes', 'jpegxl_bytes'))
        baseline = old_summary[group]
        if totals != (baseline['voxels'], baseline['bytes'], baseline['jpegxl_bytes']):
            raise ValueError(f'IXI {group} baseline totals differ')
    for case in cases:
        t2, pd = (baseline_by_slot['ixi', case, mode]['shape'] for mode in domain.MODES['ixi'])
        if t2 != pd:
            raise ValueError(f'IXI paired voxel grids differ for {case}')

    manifest = dict(release_sha256=release_sha, paired_cases=cases,
                    standalone_cases=list(dict.fromkeys(job['case'] for job in groups['standalone'])),
                    old_shared_bytes={group: old_summary[group]['resources'] for group in groups},
                    volumes=tasks)
    write(HERE / 'ixi-full-manifest.json', manifest, immutable=True)
    return manifest


def verified_row(job, release_sha):
    path = proof_path(job)
    record = read(path)
    decoded = record['decode']
    stream_path = path.with_name(job['modality'] + '.stream')
    if (record['job'] != job or not record['exact'] or record['release_sha256'] != release_sha
            or decoded['sha256'] != job['sha256']
            or any(record[key] != decoded[key] for key in ('dtype', 'shape', 'stream_sha256'))
            or stream_path.stat().st_size != record['bytes']
            or digest(stream_path) != record['stream_sha256']):
        raise ValueError(f'IXI lossless proof differs for {volume_id(job)}')
    fields = {key: value for key, value in job.items() if key != 'scope'}
    return dict(**fields, cohort_source='full' if 'scope' in job else 'pilot',
                bytes=record['bytes'], dtype=record['dtype'], exact=True,
                stream_sha256=record['stream_sha256'], encode_seconds=record['encode_seconds'],
                decode_seconds=decoded['decode_seconds'])


def summarize_group(rows, shared_bytes, old_shared_bytes, paired=False):
    totals = {key: sum(row[key] for row in rows)
              for key in ('voxels', 'bytes', 'original_bytes', 'jpegxl_bytes',
                          'encode_seconds', 'decode_seconds')}
    voxel_count = totals['voxels']
    size = totals['bytes']
    old_size = totals['original_bytes']
    archive_size = size + shared_bytes
    old_archive_size = old_size + old_shared_bytes
    return dict(subjects=len({row['case'] for row in rows}), volumes=len(rows), exact=len(rows),
                **totals, bpv={key: 8 * totals[key] / voxel_count
                               for key in ('bytes', 'original_bytes', 'jpegxl_bytes')},
                joint_bpv=16 * size / voxel_count if paired else None,
                inclusive_bpv=8 * archive_size / voxel_count,
                shared_bytes=shared_bytes, old_shared_bytes=old_shared_bytes,
                archive_bytes=archive_size, old_archive_bytes=old_archive_size,
                a6_minus_old_archive_bytes=archive_size - old_archive_size,
                a6_minus_jpegxl_archive_bytes=archive_size - totals['jpegxl_bytes'])


def summarize(manifest):
    rows = [verified_row(job, manifest['release_sha256']) for job in manifest['volumes']]
    release = read(RELEASE)
    ixipreset = release['datasets']['ixi']
    weights = ixipreset['assets']['calibrator']['bytes']
    libraries = sum(asset['bytes'] for asset in release['libraries'].values())
    paired_cases = set(manifest['paired_cases'])
    groups = dict(paired=[row for row in rows if row['case'] in paired_cases],
                  standalone=[row for row in rows if row['case'] not in paired_cases],
                  summary=rows)
    metrics = {name: summarize_group(group, weights + libraries,
                                     manifest['old_shared_bytes'][name], paired=name == 'paired')
               for name, group in groups.items()}
    output = dict(release_sha256=manifest['release_sha256'], parameters=ixipreset['parameters'],
                  weights_bytes=weights, decoder_libraries_bytes=libraries,
                  reused_pilot_volumes=sum(row['cohort_source'] == 'pilot' for row in rows),
                  timing='Per-volume CUDA encode and independent CUDA decode elapsed times. '
                         'The full run shares the GPU with other evaluations and reuses six pilot timings.',
                  **metrics)
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    atomic_data(HERE / 'ixi-full-volumes.csv', buffer.getvalue().encode('utf-8'))
    write(HERE / 'ixi-full-summary.json', output)
    print(output, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-only', action='store_true')
    options = parser.parse_args()
    plan = lock_full()
    cached = [verified_row(job, plan['release_sha256'])
              for job in plan['volumes'] if proof_path(job).exists()]
    if sum(row['cohort_source'] == 'pilot' for row in cached) != 6:
        raise ValueError('Missing an IXI pilot lossless proof')
    print(f'Frozen IXI A6: {len(plan["paired_cases"])} paired subjects, '
          f'{len(plan["volumes"])} volumes, {len(cached)} already verified', flush=True)
    if not options.prepare_only:
        run(plan, workers=1)
        summarize(plan)
