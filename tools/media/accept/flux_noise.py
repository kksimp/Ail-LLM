import sys, numpy as np, mlx.core as mx
seed, size, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
l = size // 16
x = mx.random.normal(shape=(1, 128, l, l), key=mx.random.key(seed))
np.save(out, np.array(x.astype(mx.float32))[0])
xb = x.astype(mx.bfloat16).astype(mx.float32)
np.save(out.replace('.npy','_bf16.npy'), np.array(xb)[0])
print(np.array(x).ravel()[:6])
