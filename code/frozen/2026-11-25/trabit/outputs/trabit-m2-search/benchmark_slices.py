"""Measure rate, losslessness, random-slice latency, and request throughput."""

import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from hashlib import sha256
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'trabit-m2'))
from prepare_trabit import save_json


def initialize(codec_root, threads=1):
    sys.path.insert(0, str(codec_root))
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)


def get_source(cache, case):
    return np.load(cache / f'{case:08d}.npy', mmap_mode='r', allow_pickle=False)


def validate_mask_modes(cache, cases, destination):
    from medlossless.bitstream_mri import FRAME
    from medlossless.brain_mask import rle_encode_mask
    from slice_codec import MASK_MODES, encode_mask, decode_mask

    rows = []
    for case in cases:
        mask = get_source(cache, case) != 0
        active = [s for s in mask if s.any()]
        row = dict(scan_id=case, active_slices=len(active), original_rle_bytes=len(rle_encode_mask(mask)))
        for mode in MASK_MODES:
            started = perf_counter()
            encoded = [encode_mask(layer, mode) for layer in active]
            seconds = perf_counter()-started
            for layer, payload in zip(active, encoded):
                if not np.array_equal(layer, decode_mask(payload, layer.shape, mode)):
                    raise ValueError(f'{case}: incorrect mask for {mode}')
            row[mode] = dict(bytes=sum(map(len, encoded))+FRAME.size*len(active), encode_seconds=seconds)
        rows.append(row)
    save_json(destination, rows)
    print({mode:sum(row[mode]['bytes'] for row in rows) for mode in MASK_MODES}, flush=True)


def stream_path(out, case, interval):
    return out / f'{case:08d}-interval-{interval}.tm2'


def encode_case(cache, out, case, checkpoint, profile, intervals, verify_all, expected_hash=None):
    from slice_codec import IndexedReader, encode, verified_model

    config_sha = sha256(json.dumps(dict(profile=profile, intervals=intervals, verify=verify_all),
                                   sort_keys=True).encode()).hexdigest()
    row_path = out / f'{case:08d}.json'
    paths = {item:stream_path(out, case, item) for item in intervals}
    if row_path.exists():
        row = json.loads(row_path.read_text())
        if (row['config_sha256'] == config_sha and row.get('input_sha256') == expected_hash and all(
                paths[item].is_file() and paths[item].stat().st_size == row['streams'][str(item)]['bytes']
                for item in intervals)):
            return row
    source = get_source(cache, case)
    digest = sha256(source).hexdigest()
    if expected_hash is not None and digest != expected_hash:
        raise ValueError(f'{case}: voxel cache checksum mismatch')
    t0 = perf_counter()
    payloads = encode(source, checkpoint, profile, intervals)
    encoding_seconds = perf_counter()-t0
    model = None
    if verify_all:
        model = (profile['checkpoint_sha256'], verified_model(checkpoint, profile['checkpoint_sha256']))
    streams = {}
    for interval, data in payloads.items():
        path = paths[interval]
        tmp = path.with_suffix('.tmp')
        tmp.write_bytes(data)
        tmp.replace(path)
        info = dict(bytes=len(data))
        if verify_all:
            with path.open('rb', buffering=0) as stream:
                t0 = perf_counter()
                reader = IndexedReader(stream, checkpoint, loaded_model=model)
                restored = reader.read_volume()
                info['volume_decode_seconds'] = perf_counter()-t0
                info['full_exact'] = restored.dtype == source.dtype and bool(np.array_equal(source, restored))
                if not info['full_exact'] or reader.bytes_read != len(data):
                    raise ValueError(f'{case} interval={interval}: exact volume validation failed')
        streams[str(interval)] = info
    row = dict(scan_id=case, voxels=int(source.size), slices=len(source), streams=streams, input_sha256=digest,
               config_sha256=config_sha, shared_encoding_seconds=encoding_seconds)
    save_json(row_path, row)
    return row


def run_encoding(codec, cache, out, cases, checkpoint, profile, intervals, jobs, verify_all, threads=1):
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    manifest = json.loads((cache / ('test-data.json' if verify_all else 'train-data.json')).read_text())
    with ProcessPoolExecutor(max_workers=jobs, initializer=initialize, initargs=(codec, threads)) as pool:
        futures = [pool.submit(encode_case, cache, out, case, checkpoint, profile, intervals, verify_all,
                               manifest[str(case)]['voxels_zyx_sha256'])
                   for case in cases]
        for future in as_completed(futures):
            row = future.result()
            rows.append(row)
            print(f'{len(rows)}/{len(cases)} scan {row["scan_id"]}: {"full exact" if verify_all else "encoded"}', flush=True)
    return sorted(rows, key=lambda row: row['scan_id'])


def query_set(cache, cases, count):
    targets = {}
    for case in cases:
        source = get_source(cache, case)
        foreground = np.flatnonzero(np.any(source != 0, axis=(1, 2)))
        rng = np.random.default_rng(12019 + case)
        targets[case] = [int(rng.choice(part)) for part in np.array_split(foreground, count) if len(part)]
    return targets


def query_stats(rows):
    times = [row['ms'] for row in rows]
    size = [row['bytes_read'] for row in rows]
    requested = [row['decoded_slices'] for row in rows]
    return dict(queries=len(rows), p50_ms=float(np.percentile(times, 50)), p95_ms=float(np.percentile(times, 95)),
                mean_payload_bytes=float(np.mean(size)), p95_payload_bytes=float(np.percentile(size, 95)),
                mean_open_header_bytes=float(np.mean([row['header_bytes'] for row in rows])),
                mean_decoded_slices=float(np.mean(requested)), max_decoded_slices=max(requested))


def query_one(reader, source, index):
    start = perf_counter()
    image, details = reader.read_slice(index)
    ms = (perf_counter()-start)*1000
    if image.dtype != source.dtype or not np.array_equal(image, source[index]):
        raise ValueError(f'Partial decoding mismatch at layer {index}')
    return dict(layer=index, ms=ms, header_bytes=reader.header_bytes, **details)


def run_queries(cache, out, targets, checkpoint, model, interval, threads):
    from slice_codec import IndexedReader

    torch.set_num_threads(threads)
    first, first_layers = next(iter(targets.items()))
    with stream_path(out, first, interval).open('rb', buffering=0) as stream:
        reader = IndexedReader(stream, checkpoint, loaded_model=model)
        reader.read_slice(first_layers[0])
    rows = []
    for case, layers in targets.items():
        source = get_source(cache, case)
        with stream_path(out, case, interval).open('rb', buffering=0) as stream:
            reader = IndexedReader(stream, checkpoint, loaded_model=model)
            rows.extend(dict(scan_id=case, **query_one(reader, source, layer)) for layer in layers)
    result = dict(interval=interval, threads=threads, **query_stats(rows), cases=rows)
    print(f'interval={interval}, threads={threads}: p95={result["p95_ms"]:.1f}ms, '
          f'{result["mean_payload_bytes"]:.0f} bytes/query', flush=True)
    return result


def throughput(cache, out, targets, checkpoint, model, interval):
    from slice_codec import IndexedReader

    torch.set_num_threads(1)
    requests = [(case, layer) for case, layers in targets.items() for layer in layers]
    sources = {case:get_source(cache, case) for case in targets}

    def request(item):
        case, layer = item
        started = perf_counter()
        with stream_path(out, case, interval).open('rb', buffering=0) as stream:
            reader = IndexedReader(stream, checkpoint, loaded_model=model)
            image, details = reader.read_slice(layer)
        row = dict(layer=layer, ms=1000*(perf_counter()-started), header_bytes=reader.header_bytes, **details)
        return case, image, row

    results = []
    for workers in (1, 2, 4):
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(request, requests[:workers]))
            t0 = perf_counter()
            responses = list(pool.map(request, requests))
            seconds = perf_counter()-t0
        rows = []
        for case, image, row in responses:
            if not np.array_equal(image, sources[case][row['layer']]):
                raise ValueError(f'{case}: concurrent random-slice decoding mismatch')
            rows.append(row)
        results.append(dict(workers=workers, threads_per_request=1, seconds=seconds,
                            queries_per_second=len(rows)/seconds, includes_open_and_parse=True,
                            **query_stats(rows)))
    return results


def aggregate(rows, intervals, checkpoint):
    voxels = sum(row['voxels'] for row in rows)
    slices = sum(row['slices'] for row in rows)
    result = []
    for interval in intervals:
        group = [row['streams'][str(interval)] for row in rows]
        length = sum(row['bytes'] for row in group)
        item = dict(interval=interval, bytes=length, bpv=8*length/voxels,
                    bpv_including_checkpoint=8*(length+checkpoint.stat().st_size)/voxels)
        if 'full_exact' in group[0]:
            item['full_exact_cases'] = sum(row['full_exact'] for row in group)
            item['full_decode_ms_per_slice_parallel'] = 1000*sum(row['volume_decode_seconds'] for row in group)/slices
        result.append(item)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec-root', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--profile', type=Path)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--phase', choices=('mask','validation','test'), required=True)
    parser.add_argument('--jobs', type=int, default=8)
    args = parser.parse_args()
    initialize(args.codec_root.resolve())
    from slice_codec import INTERVALS, verified_model

    split = json.loads((args.cache / 'split.json').read_text())
    if args.phase == 'mask':
        args.output.parent.mkdir(parents=True, exist_ok=True)
        validate_mask_modes(args.cache, split['validation'], args.output)
        return

    profile = json.loads(args.profile.read_text())
    checkpoint = args.profile.parent / profile['checkpoint']
    model = (profile['checkpoint_sha256'], verified_model(checkpoint, profile['checkpoint_sha256']))
    validation = args.phase == 'validation'
    cases = split[args.phase]
    targets = query_set(args.cache, cases, 4 if validation else 5)
    # Keep unbounded trials comparable across depths without repeatedly decoding each scan's prefix.
    sparse = {case:[layers[index % len(layers)]] for index, (case,layers) in enumerate(targets.items()) if layers}
    selected = {} if validation else json.loads((args.profile.parent / 'decode-search.json').read_text())['selected']
    intervals = INTERVALS if validation else tuple(dict.fromkeys((selected['balanced_interval'], selected['lowest_rate_interval'], 1)))
    out = args.run / args.phase
    rows = run_encoding(args.codec_root.resolve(), args.cache.resolve(), out.resolve(), cases,
                        checkpoint.resolve(), profile, intervals, args.jobs, not validation)
    rates = aggregate(rows, intervals, checkpoint)
    timing = []
    if validation:
        timing = [run_queries(args.cache, out, sparse if item == 0 else targets, checkpoint, model, item, 1)
                  for item in intervals]
        lowest = min(rates, key=lambda row: row['bpv'])
        threshold = lowest['bpv']*1.005
        eligible = {row['interval'] for row in rates if row['bpv'] <= threshold}
        balance = min((row for row in timing if row['interval'] in eligible), key=lambda row: row['p95_ms'])['interval']
        for interval in dict.fromkeys((balance, 1)):
            for count in (2, 4):
                try:
                    timing.append(run_queries(args.cache, out, targets, checkpoint, model, interval, count))
                except ValueError as error:
                    timing.append(dict(interval=interval, threads=count, error=str(error)))
                    print(f'interval={interval}, threads={count}: {error}', flush=True)
        best_threads = min((row for row in timing if row['interval'] == balance and 'error' not in row),
                           key=lambda row: row['p95_ms'])['threads']
        selected = dict(balanced_interval=balance, lowest_rate_interval=lowest['interval'],
                        threads=best_threads, max_rate_premium_fraction=0.005)
        worker_trials = throughput(args.cache, out, targets, checkpoint, model, balance)
    else:
        requested_threads = selected['threads']
        try:
            timing = [run_queries(args.cache, out, sparse if item == 0 else targets, checkpoint, model,
                                  item, requested_threads) for item in intervals]
        except ValueError as error:
            if requested_threads == 1:
                raise
            print(f'Thread setting {requested_threads} failed exact decoding; retrying with 1 thread: {error}', flush=True)
            selected = dict(selected, test_thread_fallback=str(error), test_threads=1)
            timing = [run_queries(args.cache, out, sparse if item == 0 else targets, checkpoint, model, item, 1)
                      for item in intervals]
        worker_trials = []
    save_json(args.output, dict(phase=args.phase, rates=rates, queries=timing, selected=selected,
                                throughput=worker_trials, full_volume_processes=args.jobs, cases=rows,
                                query_convention='warm model and file handle, no decoded-slice cache; '
                                                 'bytes returned by unbuffered OS file reads; header separate'))
    print('Selected:', selected, flush=True)
    print(json.dumps(rates, indent=2), flush=True)


if __name__ == '__main__':
    main()
