"""Merge run_native.sh JSON lines into native.json (SPEC format + extra fields)."""
import json, sys, os, subprocess

def epb_count(path):
    """Emulation-prevention bytes (00 00 03) inside coded-slice NAL units (types 1, 5)."""
    data = open(path, 'rb').read()
    if path.endswith('.mp4'):
        try:  # system ffmpeg: convert to Annex B
            data = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-map', '0:v:0', '-c', 'copy',
                                   '-bsf:v', 'h264_mp4toannexb', '-f', 'h264', '-'],
                                  capture_output=True, check=True).stdout
        except Exception:
            return None
    n = 0
    for nal in data.split(b'\x00\x00\x01'):
        if nal and (nal[0] & 0x1f) in (1, 5):
            n += nal.count(b'\x00\x00\x03')
    return n

out = []
lab = sys.argv[2]
for line in open(sys.argv[1]):
    j = json.loads(line)
    r, full, track = j['replay'], j['full'], j['track']
    e = {
        'file': r['file'],
        'format': 'h264-cabac' if track == 'h264' else 'aac-huffman',
        'units': r['units'],
        'native_payload_bytes': r['native_payload_bytes'],
        'symbols': r['symbols'],
        'raw_bits': r['raw_bits'],
        'native_entropy_decode_ns': r['native_entropy_decode_ns'],
        'native_entropy_encode_ns': r['native_entropy_encode_ns'],
        'full_decode_ns': full['full_decode_ns'],
        'decode_msym_per_s': round((r['symbols'] + r['raw_bits']) / r['native_entropy_decode_ns'] * 1e3, 1),
        'reps': r['reps'],
    }
    base = r['file'].split('#')[0]
    vid = os.path.join(lab, 'videos', base)
    e['file_bytes'] = os.path.getsize(vid)
    if track == 'h264':
        stem = os.path.splitext(base)[0]
        e.update({
            'ctx_bins': r['ctx_bins'], 'bypass_bins': r['bypass_bins'],
            'terminate_bins': r['terminate_bins'],
            'native_consumed_bytes': r['native_consumed_bytes'],
            'encode_replay_bytes': r['encode_replay_bytes'],
            'encode_replay_vs_native': round(r['encode_replay_bytes'] / r['native_payload_bytes'], 5),
            'emulation_prevention_bytes_in_slices': epb_count(vid),
            'dumps': [os.path.join(lab, 'dumps', stem + s) for s in ('.ctx.pvst', '.se.pvst', '.lvl.pvst')],
            'lvl_variant_symbols': r['lvl_variant_symbols'],
        })
    else:
        stem = os.path.splitext(base)[0]
        e.update({
            'native_payload_bits': r['native_payload_bits'],
            'huffman_codewords': r['huffman_codewords'],
            'encode_replay_bits': r['encode_replay_bits'],
            'decode_timing': 'replay of ffmpeg get_vlc2/get_bits over the recorded bit positions (no dequant)',
            'dumps': [os.path.join(lab, 'dumps', stem + '.aac.pvst')],
        })
    out.append(e)
json.dump(out, sys.stdout, indent=1)
print()
