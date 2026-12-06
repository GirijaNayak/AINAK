import os
import hashlib
import zipfile

def get_hash(path):
    if not os.path.exists(path):
        return 'MISSING'
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while chunk := f.read(8192 * 1024):
            h.update(chunk)
    return h.hexdigest()

files = [
    'artifacts/v2/fusion/best.pt',
    'artifacts/v2/vision/best.pt',
    'artifacts/v2/gesture/best.pt',
    'artifacts/audio/Cnn14_mAP=0.431.pth',
    'artifacts/audio/downstream_mlp.pt',
    'artifacts/fusion/fusion.pt',
    'checkpoints/fusion/best.pt',
    'checkpoints/vision/best.pt',
    'checkpoints/gesture/best.pt',
    'checkpoints/audio/Cnn14_mAP=0.431.pth',
    'checkpoints/audio/downstream_mlp.pt',
    'checkpoints/fusion_v1/fusion.pt',
    'artifacts/v2/vision/yolo_world_classes.json',
    'artifacts/v2/gesture/label_map.json',
    'artifacts/v2/fusion/training_config.json',
    'configs/hazard_policy_v2.json',
    'artifacts/hazard/hazard_policy_v2.json',
    'outputs/ainak_v2_colab_starter_bundle.zip'
]

print("=== CHECKPOINT AUDIT ===")
for f in files:
    h = get_hash(f)
    sz = os.path.getsize(f) if os.path.exists(f) else 0
    full_h = h if h != 'MISSING' else 'MISSING'
    print(f"{f:45} | Size: {sz:10} | Hash: {full_h}")

zpath = 'outputs/ainak_v2_colab_starter_bundle.zip'
if os.path.exists(zpath):
    print("\n=== EXISTING STARTER BUNDLE ZIP INVENTORY ===")
    with zipfile.ZipFile(zpath, 'r') as z:
        items = z.infolist()
        print(f"Total files in {zpath}: {len(items)}")
        total_size = sum(i.file_size for i in items)
        print(f"Total uncompressed size: {total_size / (1024*1024):.2f} MB")
        for i in items:
            print(f"  {i.filename:60} | {i.file_size:10} bytes")
