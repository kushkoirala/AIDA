import json
from pathlib import Path
with open(Path(__file__).resolve().parent / 'assets' / 'aircraft' / 'Cessna172.gltf') as f:
    g = json.load(f)
print("Asset:", json.dumps(g.get('asset'), indent=2))
print("\nScenes:", json.dumps(g.get('scenes'), indent=2))
print(f"\nNodes: {len(g.get('nodes', []))} total")
for i, n in enumerate(g.get('nodes', [])[:15]):
    print(f"  [{i}] name={n.get('name','?'):30s} mesh={n.get('mesh','--'):>4}  children={n.get('children','--')}")
    if 'translation' in n: print(f"       translation={n['translation']}")
    if 'rotation' in n: print(f"       rotation={n['rotation']}")
    if 'scale' in n: print(f"       scale={n['scale']}")

# Check bounding box from accessors
import struct
print(f"\nAccessors: {len(g.get('accessors', []))}")
# Find position accessor ranges
for i, a in enumerate(g.get('accessors', [])[:5]):
    if a.get('type') == 'VEC3':
        print(f"  [{i}] VEC3  min={a.get('min')}  max={a.get('max')}")
