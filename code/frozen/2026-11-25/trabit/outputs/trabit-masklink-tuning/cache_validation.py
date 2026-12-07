from concurrent.futures import ProcessPoolExecutor
import pickle
from tuned_codec import WORK, pilot, extract, verified_model, np

def cache(scan):
    return cache_mode(scan,False)

def extended_cache(scan):
    return cache_mode(scan,True)

def deep_cache(scan):
    return cache_mode(scan,'deep')

def cache_mode(scan,extended):
    profile = pilot.read_json(pilot.TRAINED/'selected-profile.json')
    model = verified_model(pilot.TRAINED/profile['checkpoint'],profile['checkpoint_sha256'])
    src = np.load(pilot.CACHE/f'{scan:08d}.npy')
    layers = extract(src, model, profile,extended)
    suffix = '-deep' if extended=='deep' else '-ext' if extended else ''
    path = WORK/f'{scan}{suffix}.pickle'
    with path.with_suffix('.tmp').open('wb') as out:
        pickle.dump(layers,out,protocol=5)
    path.with_suffix('.tmp').replace(path)
    print('cached',scan,flush=True)

if __name__ == '__main__':
    ids = pilot.read_json(pilot.HERE/'protocol.json')['cases']
    with ProcessPoolExecutor(3,initializer=pilot.initialize) as pool:
        import sys
        list(pool.map(deep_cache if '--deep' in sys.argv else extended_cache if '--extended' in sys.argv else cache, ids))
