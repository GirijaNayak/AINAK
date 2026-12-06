import numpy as np

data = np.load('datasets/v2_fusion/features/ep_subject_p01_ENVIRO_0000.npz')
print('Keys in npz:', list(data.keys()))
for k in data.keys():
    v = data[k]
    print(f'  {k}: shape {getattr(v, "shape", type(v))}')
    if getattr(v, "size", 0) <= 5:
        print(f'     value: {v}')
