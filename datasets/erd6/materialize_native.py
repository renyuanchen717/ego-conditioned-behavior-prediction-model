"""Resolve public split metadata against user-supplied licensed native WOMD records."""
import argparse
import json
from pathlib import Path

def main():
    import tensorflow as tf
    from waymo_open_dataset.protos import scenario_pb2
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    here = Path(__file__).resolve().parent
    rows = {s: [json.loads(l) for l in (here / (s + '.jsonl')).read_text().splitlines() if l.strip()] for s in ('train', 'val')}
    needed = {r['root_scene_id'] for rs in rows.values() for r in rs}
    found = {}
    args.output.mkdir(parents=True, exist_ok=True)
    records = args.output / 'native'; records.mkdir(exist_ok=True)
    sources = sorted(p for p in args.source.rglob('*') if p.is_file() and ('tfrecord' in p.name or p.suffix == '.record'))
    if not sources:
        raise RuntimeError('No native TFRecord shards found')
    for source in sources:
        for raw in tf.data.TFRecordDataset(str(source)):
            payload = bytes(raw.numpy())
            scene = scenario_pb2.Scenario.FromString(payload)
            sid = scene.scenario_id
            if sid not in needed or sid in found:
                continue
            if len(scene.timestamps_seconds) != 91 or scene.current_time_index != 10:
                raise RuntimeError('Unexpected window for ' + sid)
            path = records / (sid + '.tfrecord')
            if path.exists():
                existing = [bytes(x.numpy()) for x in tf.data.TFRecordDataset(str(path))]
                if existing != [payload]:
                    raise RuntimeError('Existing record differs: ' + str(path))
            else:
                with tf.io.TFRecordWriter(str(path)) as writer:
                    writer.write(payload)
            found[sid] = {str(t.id) for t in scene.tracks}
        if len(found) == len(needed):
            break
    missing = sorted(needed - found.keys())
    (args.output / 'missing_scenes.json').write_text(json.dumps(missing, indent=2))
    if missing:
        raise RuntimeError(f'Missing {len(missing)} scenes; see missing_scenes.json')
    for split, rs in rows.items():
        resolved = []
        for r in rs:
            if r['conditioning_id'] not in found[r['root_scene_id']]:
                raise RuntimeError('Conditioning track missing: ' + r['sample_id'])
            resolved.append(dict(r, native_record='native/' + r['root_scene_id'] + '.tfrecord'))
        (args.output / (split + '.jsonl')).write_text(''.join(json.dumps(r) + '\n' for r in resolved))
    print(json.dumps({'unique_native_records': len(found), 'train': len(rows['train']), 'val': len(rows['val'])}))

if __name__ == '__main__':
    main()
