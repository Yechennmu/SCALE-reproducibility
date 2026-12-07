"""Indexed single-sequence M2 Flat-Final streams with bounded slice dependencies."""

from functools import lru_cache, partial
from hashlib import sha256
import json
from math import prod
from pathlib import Path
from struct import Struct
from zlib import crc32

import numpy as np
import zstandard

from medlossless import codec_mri_flatfinal as flat
from medlossless.bitstream_mri import BitstreamError, JPEG_LS, ZSTD, ZERO_LAYER, pack_frame, read_frame
from medlossless.brain_mask import rle_decode_mask, rle_encode_mask
from medlossless.codec_mri_flat import load_checkpoint
from medlossless.codec_g0 import canonical_pixels, decode_image, encode_image
from entropy_geometry import check_geometry, rice_indexes
from residual_coding import check_residual, encode_residual, decode_residual


MAGIC = b'TRBM2IDX'
PREFIX = Struct('<8sHII')
OFFSET = Struct('<Q')
VERSION = 1
INTERVALS = (1, 2, 4, 8, 16, 32, 64, 128, 0)
MASK_MODES = ('rle', 'pack-zstd-1', 'pack-zstd-3', 'pack-zstd-9', 'pack-zstd-15', 'pack-zstd-19',
              'delta-zstd-3', 'delta-zstd-9', 'delta-zstd-15')
MASK_BLOCKS = (1, 2, 4, 8, 16, 32, 64, 176)
BLOCK_MODES = ('pack-zstd-9', 'pack-zstd-15', 'pack-zstd-19',
               'zdelta-zstd-9', 'zdelta-zstd-15', 'zdelta-zstd-19')
COARSE_MODES = ('jpeg-ls', 'zstd-1', 'zstd-9', 'zstd-19', 'minimum')
STANDALONE_JPEGLS = 3


@lru_cache(maxsize=8)
def compressor(level):
    return zstandard.ZstdCompressor(level=level)


def encode_mask(mask, mode):
    if mode == 'rle':
        return rle_encode_mask(mask[None])
    bits = mask
    if mode.startswith(('delta-', 'zdelta-')):
        bits = mask.copy()
        bits[1:] ^= mask[:-1]
    packed = np.packbits(bits.reshape(-1), bitorder='little')
    return compressor(int(mode.rsplit('-', 1)[1])).compress(packed)


def decode_mask(payload, shape, mode):
    try:
        if mode == 'rle':
            return rle_decode_mask(payload, (1, *shape))[0]
        size = (prod(shape) + 7) // 8
        if zstandard.frame_content_size(payload) != size:
            raise ValueError('invalid packed mask size')
        packed = zstandard.ZstdDecompressor().decompress(payload, max_output_size=size, allow_extra_data=False)
        bits = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=prod(shape),
                             bitorder='little').reshape(shape)
        if mode.startswith(('delta-', 'zdelta-')):
            np.bitwise_xor.accumulate(bits, axis=0, out=bits)
        return bits.view(np.bool_)
    except (ValueError, zstandard.ZstdError) as error:
        raise BitstreamError(f'invalid TRABIT slice mask: {error}') from error


def reset_at(index, interval):
    return index == 0 or (interval != 0 and index % interval == 0)


def stage_profiles(profile):
    levels = profile['levels']
    return (flat._check_rice_profile(profile['rice_mixed'], levels),
            flat._check_rice_profile(profile['rice_reset'], levels))


def encode_coarse(image, offset, mode):
    if mode == 'jpeg-ls':
        return encode_image(image, offset)
    raw = canonical_pixels(image)
    if mode == 'minimum':
        return min([encode_image(image, offset),
                    *((ZSTD, compressor(level).compress(raw)) for level in (1, 9, 19))],
                   key=lambda candidate: len(candidate[1]))
    return ZSTD, compressor(int(mode.rsplit('-', 1)[1])).compress(raw)


def encode_layers(source, model, profile, intervals, use_template):
    """Generate each required form once, and reuse it for every interval."""
    levels = profile['levels']
    mixed, reset = stage_profiles(profile)
    mixed_geometry = check_geometry(profile.get('geometry_mixed'), levels)
    reset_geometry = check_geometry(profile.get('geometry_reset'), levels)
    indexers = (partial(rice_indexes, geometry_table=mixed_geometry),
                partial(rice_indexes, geometry_table=reset_geometry))
    tables = tuple(check_residual(profile.get(key), levels) for key in ('residual_mixed','residual_reset'))
    def entropy(symbols, indexes, level, stage, table):
        return encode_residual(symbols, indexes, table[level][stage == 'B'])
    encoders = tuple(partial(entropy, table=table) for table in tables)
    coarse = partial(encode_coarse, mode=profile.get('coarse_mode', 'jpeg-ls'))
    zero = np.zeros(source.shape[1:], dtype=source.dtype)
    refs = (zero, zero)
    layers = {interval: [] for interval in intervals}
    for index, image in enumerate(source):
        mask = image != 0
        if not mask.any():
            for group in layers.values():
                group.append((ZERO_LAYER, b''))
            continue
        mask_payload = (pack_frame(encode_mask(mask, profile['mask_mode']))
                        if profile.get('mask_block', 1) == 1 and not use_template else b'')
        standalone = None
        if profile.get('hybrid_jpegls', False):
            standalone_codec, data = encode_image(image, 32768)
            if standalone_codec == JPEG_LS:
                standalone = pack_frame(data)
        encoded = {}
        prediction_cache = {}
        for interval, group in layers.items():
            independent = reset_at(index, interval)
            if independent not in encoded:
                codec, frames, _ = flat._encode_slice(
                    image, refs, None, levels, 32768, model, mask, version=flat.NO_ANCHOR_VERSION,
                    entropy_previous=None if independent else source[index-1], uniform_rice=True,
                    rice_profile=reset if independent else mixed,
                    rice_indexer=indexers[independent], coarse_encoder=coarse,
                    entropy_encoder=encoders[independent], prediction_cache=prediction_cache,
                )
                encoded[independent] = (codec, mask_payload + frames)
                if standalone is not None and len(standalone) < len(encoded[independent][1]):
                    encoded[independent] = (STANDALONE_JPEGLS, standalone)
            group.append(encoded[independent])
    return layers


def encode_mask_blocks(source, profile, layers):
    block = profile.get('mask_block', 1)
    if block == 1:
        return []
    payloads = []
    for start in range(0, len(source), block):
        mask = source[start:start+block] != 0
        for index, (codec, _) in enumerate(layers[start:start+block]):
            if codec == STANDALONE_JPEGLS:
                mask[index] = False
        payloads.append(pack_frame(encode_mask(mask, profile['mask_mode'])) if mask.any() else b'')
    return payloads


def pack_volume(source, layers, profile, interval, mask_blocks, use_template):
    meta = dict(shape=list(source.shape), dtype=source.dtype.str, levels=profile['levels'],
                checkpoint_sha256=profile['checkpoint_sha256'], interval=interval, mask_mode=profile['mask_mode'],
                rice_mixed=profile['rice_mixed'], rice_reset=profile['rice_reset'],
                coarse_codec_ids=[codec for codec, _ in layers])
    for field in ('geometry_mixed', 'geometry_reset', 'residual_mixed', 'residual_reset'):
        if field in profile:
            meta[field] = profile[field]
    if mask_blocks:
        meta.update(mask_block=profile['mask_block'], mask_lengths=list(map(len, mask_blocks)))
    if use_template:
        meta['mask_template'] = True
    header = json.dumps(meta, sort_keys=True, separators=(',', ':')).encode('ascii')
    data_start = PREFIX.size + len(header) + OFFSET.size * (len(layers) + 1) + sum(map(len, mask_blocks))
    offsets = [data_start]
    for _, layer in layers:
        offsets.append(offsets[-1] + len(layer))
    table = b''.join(OFFSET.pack(offset) for offset in offsets)
    prefix = PREFIX.pack(MAGIC, VERSION, len(header), crc32(header + table))
    return b''.join((prefix, header, table, *mask_blocks, *(layer for _, layer in layers)))


def encode(source, checkpoint, profile, intervals):
    source = np.asarray(source)
    if source.ndim != 3 or not source.size or source.dtype != np.dtype('<i2'):
        raise ValueError('TRABIT indexed streams require a nonempty int16 volume')
    if not intervals or len(set(intervals)) != len(intervals) or any(item not in INTERVALS for item in intervals):
        raise ValueError('invalid TRABIT reset intervals')
    block = profile.get('mask_block', 1)
    if (block not in MASK_BLOCKS or profile['mask_mode'] not in (MASK_MODES if block == 1 else BLOCK_MODES)
            or not 1 <= profile['levels'] <= 8):
        raise ValueError('invalid TRABIT mask mode or levels')
    checkpoint = Path(checkpoint)
    model = verified_model(checkpoint, profile['checkpoint_sha256'])
    template = model.trabit_mask
    use_template = (profile.get('mask_template', False) and template is not None
                    and np.array_equal(source != 0, template))
    groups = encode_layers(source, model, profile, intervals, use_template)
    return {interval: pack_volume(source, layers, profile, interval,
                                  [] if use_template else encode_mask_blocks(source, profile, layers), use_template)
            for interval, layers in groups.items()}


def verified_model(checkpoint, expected):
    if sha256(checkpoint.read_bytes()).hexdigest() != expected:
        raise BitstreamError('TRABIT checkpoint hash mismatch')
    model, record = load_checkpoint(checkpoint)
    if model.flat_variant != 'm2flat':
        raise BitstreamError('TRABIT indexed streams require M2 Flat-Final')
    model.trabit_zero_reference_cache = {}
    model.trabit_mask = None
    if 'trabit_mask_zstd' in record:
        shape = record['trabit_mask_shape']
        if len(shape) != 3 or any(type(size) is not int or not 1 <= size <= 8192 for size in shape) or prod(shape) > 1 << 27:
            raise BitstreamError('invalid TRABIT template shape')
        model.trabit_mask = decode_mask(record['trabit_mask_zstd'], tuple(shape), 'pack-zstd-19')
        model.trabit_mask.flags.writeable = False
    return model


class IndexedReader:
    """Read only the header, required masks, and requested dependency chain."""

    def __init__(self, file, checkpoint, *, loaded_model=None):
        self.file = file
        self.bytes_read = 0
        file.seek(0, 2)
        total_size = file.tell()
        file.seek(0)
        magic, version, header_length, checksum = PREFIX.unpack(self._read(PREFIX.size))
        if magic != MAGIC or version != VERSION or not 0 < header_length <= min(total_size-PREFIX.size, 1 << 20):
            raise BitstreamError('invalid TRABIT stream header')
        header = self._read(header_length)
        try:
            meta = json.loads(header)
            depth, height, width = meta['shape']
            intervals, levels = meta['interval'], meta['levels']
            codecs = meta['coarse_codec_ids']
            block = meta.get('mask_block', 1)
            use_template = meta.get('mask_template', False)
            mask_lengths = meta.get('mask_lengths', [])
            if (any(type(item) is not int or not 1 <= item <= 8192 for item in meta['shape'])
                    or height * width > 1 << 24 or np.dtype(meta['dtype']) != np.dtype('<i2')
                    or type(intervals) is not int or intervals not in INTERVALS
                    or type(levels) is not int or not 1 <= levels <= 8
                    or type(block) is not int or block not in MASK_BLOCKS
                    or type(use_template) is not bool or (use_template and block != 1)
                    or meta['mask_mode'] not in (MASK_MODES if block == 1 and not use_template else BLOCK_MODES)
                    or type(mask_lengths) is not list or len(mask_lengths) != (0 if block == 1 else (depth+block-1)//block)
                    or any(type(size) is not int or not 0 <= size <= total_size for size in mask_lengths)
                    or len(codecs) != depth or any(type(item) is not int or item not in (ZERO_LAYER, JPEG_LS, ZSTD, STANDALONE_JPEGLS)
                                                   for item in codecs)):
                raise ValueError('invalid stream metadata')
            self.mixed, self.reset = stage_profiles(meta)
            self.indexers = tuple(partial(rice_indexes, geometry_table=check_geometry(meta.get(field), levels))
                                  for field in ('geometry_mixed', 'geometry_reset'))
            self.residual_tables = tuple(check_residual(meta.get(field), levels)
                                         for field in ('residual_mixed','residual_reset'))
        except (ValueError, KeyError, TypeError, OverflowError) as error:
            raise BitstreamError(f'invalid TRABIT metadata: {error}') from error
        table = self._read(OFFSET.size * (depth + 1))
        offsets = [item[0] for item in OFFSET.iter_unpack(table)]
        mask_offsets = [self.bytes_read]
        for size in mask_lengths:
            mask_offsets.append(mask_offsets[-1] + size)
        if (crc32(header + table) != checksum or offsets[0] != mask_offsets[-1] or offsets[-1] != total_size
                or any(end < start or (end == start) != (codec == ZERO_LAYER)
                       for start, end, codec in zip(offsets, offsets[1:], codecs))
                or any((size == 0) != (not any(code in (JPEG_LS, ZSTD)
                                               for code in codecs[i*block:(i+1)*block]))
                       for i, size in enumerate(mask_lengths))):
            raise BitstreamError('invalid TRABIT header or layer offsets')
        if loaded_model is None:
            self.model = verified_model(Path(checkpoint), meta['checkpoint_sha256'])
        else:
            digest, self.model = loaded_model
            if digest != meta['checkpoint_sha256']:
                raise BitstreamError('TRABIT checkpoint hash mismatch')
        self.meta = dict(meta, group=0, signed_offset=32768, bits_stored=16)
        self.offsets = offsets
        self.mask_offsets = mask_offsets
        self.mask_block = block
        self.mask_cache = None
        self.template = self.model.trabit_mask if use_template else None
        if use_template and (self.template is None or self.template.shape != (depth,height,width)
                             or not np.array_equal(np.any(self.template,axis=(1,2)),
                                                   np.asarray(codecs) != ZERO_LAYER)):
            raise BitstreamError('stream does not match the TRABIT mask template')
        self.depth = depth
        self.shape = (height, width)
        self.zero = np.zeros(self.shape, dtype=np.int16)
        self.zero.flags.writeable = False
        self.header_bytes = self.bytes_read

    def _read(self, size):
        data = self.file.read(size)
        self.bytes_read += len(data)
        if len(data) != size:
            raise BitstreamError('truncated TRABIT stream')
        return data

    def _decode(self, index, previous):
        if self.meta['coarse_codec_ids'][index] == ZERO_LAYER:
            return self.zero
        begin, end = self.offsets[index:index+2]
        self.file.seek(begin)
        layer = memoryview(self._read(end-begin))
        if self.meta['coarse_codec_ids'][index] == STANDALONE_JPEGLS:
            payload, finish = read_frame(layer, 0, len(layer))
            if finish != len(layer):
                raise BitstreamError('unexpected bytes after standalone JPEG-LS layer')
            return decode_image(JPEG_LS, payload, self.shape, np.dtype('<i2'), 32768, 16)
        if self.template is not None:
            position = 0
            mask = self.template[index]
        elif self.mask_block == 1:
            payload, position = read_frame(layer, 0, len(layer))
            mask = decode_mask(payload, self.shape, self.meta['mask_mode'])
        else:
            position = 0
            group, in_group = divmod(index, self.mask_block)
            if self.mask_cache is None or self.mask_cache[0] != group:
                first, last = self.mask_offsets[group:group+2]
                self.file.seek(first)
                data = memoryview(self._read(last-first))
                payload, finish = read_frame(data, 0, len(data))
                if finish != len(data):
                    raise BitstreamError('unexpected bytes after TRABIT mask block')
                size = min(self.mask_block, self.depth-group*self.mask_block)
                self.mask_cache = group, decode_mask(payload, (size, *self.shape), self.meta['mask_mode'])
            mask = self.mask_cache[1][in_group]
        reset = reset_at(index, self.meta['interval'])
        table = self.residual_tables[reset]
        def entropy(data, indexes, level, stage):
            return decode_residual(data, indexes, table[level][stage == 'B'])
        result = flat._decode_slice(self.meta, layer, position, len(layer), index, self.model,
                                    (self.zero, self.zero), None, mask, version=flat.NO_ANCHOR_VERSION,
                                    entropy_previous=None if reset else previous, uniform_rice=True,
                                    rice_profile=self.reset if reset else self.mixed,
                                    rice_indexer=self.indexers[reset], entropy_decoder=entropy)
        if not np.array_equal(result != 0, mask):
            raise BitstreamError('TRABIT slice mask disagrees with recovered support')
        return result

    def read_slice(self, index):
        if type(index) is not int or not 0 <= index < self.depth:
            raise IndexError(index)
        before = self.bytes_read
        self.mask_cache = None
        interval = self.meta['interval']
        first = index - index % interval if interval else 0
        codecs = self.meta['coarse_codec_ids']
        while index > first and codecs[first] == ZERO_LAYER:
            first += 1
        if codecs[index] == ZERO_LAYER:
            return self.zero.copy(), dict(bytes_read=0, decoded_slices=0)
        for prior in range(index-1, first-1, -1):
            if codecs[prior] == STANDALONE_JPEGLS:
                first = prior
                break
            if codecs[prior] == ZERO_LAYER:
                first = prior + 1
                break
        if codecs[index] == STANDALONE_JPEGLS:
            first = index
        previous = None if reset_at(first, interval) else self.zero
        for current in range(first, index+1):
            previous = self._decode(current, previous)
        return previous, dict(bytes_read=self.bytes_read-before, decoded_slices=index-first+1)

    def read_volume(self):
        result = np.empty((self.depth, *self.shape), dtype=np.int16)
        previous = None
        self.mask_cache = None
        for index in range(self.depth):
            previous = self._decode(index, previous)
            result[index] = previous
        return result
