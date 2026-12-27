from contextlib import nullcontext
from functools import partial
from operator import index

import jax
import jax.numpy as jnp
import jax.random as rnd


_MAX_BLOCK_SIZE = 1024**2
_MAX_BATCH_SIZE = 4 * 1024**2
_MAX_BATCH_BLOCKS = 256


class Parallel_rng:
    """Generate a reproducible random stream independently of its partitioning.

    ``nsub`` limits the number of samples in a random block; blocks are capped
    at 2**20 samples to bound temporary allocations. Changing the block size
    changes the stream. This stream differs from earlier versions of atmo3.

    The caller assigns global sample ranges to devices or processes and
    assembles any sharded array. All participants must use the same seed,
    effective block size, dtype, and JAX PRNG configuration. Overlapping
    ranges intentionally produce the same samples.

    Block keys are derived by folding both 32-bit halves of the global block
    ID into the seed. Their statistical quality depends on the JAX PRNG;
    Threefry is recommended over JAX's experimental RBG implementations.
    Pseudorandom streams and finite tests do not guarantee independence.
    """

    def __init__(self, **kwargs):
        self.force_no_gpu = kwargs.get('force_no_gpu', False)
        self._seedkey = kwargs.get('seedkey', rnd.PRNGKey(123456789))
        if isinstance(self._seedkey, int):
            self._seedkey = rnd.PRNGKey(self._seedkey)
        self._PRNGkey = self._seedkey
        self.nsub = index(kwargs.get('nsub', 1024**3))
        if self.nsub <= 0:
            raise ValueError('nsub must be positive')
        self.dtype = kwargs.get('dtype', jnp.float32)

    def set_seedkey(self, mc):
        if isinstance(mc, int):
            self._PRNGkey = rnd.fold_in(self._seedkey, mc)
        else:
            print('ERROR: mc must be an integer')
            exit()

    @staticmethod
    @partial(jax.jit, static_argnames=('num_seqs', 'size', 'nsub', 'dtype'))
    def _jit_generate(prng_key, start_low, start_high, offset, num_seqs, size, nsub, dtype):
        seq_low = start_low + jnp.arange(num_seqs, dtype=jnp.uint32)
        seq_high = start_high + (seq_low < start_low).astype(jnp.uint32)
        def generate_block(seq_id):
            high, low = seq_id
            key = rnd.fold_in(rnd.fold_in(prng_key, high), low)
            return rnd.normal(key, dtype=dtype, shape=(nsub,))

        # vmap over random sampling is not per-key for JAX's RBG implementations.
        blocks = jax.lax.map(generate_block, (seq_high, seq_low))
        return jax.lax.dynamic_slice(blocks.reshape(-1), (offset,), (size,))

    def generate(self, **kwargs):
        """Return normal samples at global positions ``[start, start + size)``.

        Global positions are Python integers; block IDs are limited to 64 bits.
        No JAX x64 configuration is changed. The returned array must fit the
        selected device, and assembling multiple batches requires extra memory.
        """
        start = index(kwargs.get('start', 0))
        size = index(kwargs.get('size', 1))
        dist = kwargs.get('dist', 'normal')
        if start < 0 or size < 0:
            raise ValueError('start and size must be non-negative')
        if dist != 'normal':
            raise ValueError(f'Unsupported distribution: {dist!r}')
        if jnp.dtype(self.dtype) == jnp.dtype('float64') and not jax.config.read('jax_enable_x64'):
            raise ValueError('float64 output requires JAX x64 to be enabled')

        block_size = min(self.nsub, _MAX_BLOCK_SIZE)
        if size and (start + size - 1) // block_size >= 2**64:
            raise ValueError('random block ID must fit in 64 bits')

        device = jax.devices('cpu')[0] if self.force_no_gpu else None
        with jax.default_device(device) if device else nullcontext():
            if not size:
                return jnp.empty((0,), dtype=self.dtype)

            key = jax.device_put(self._PRNGkey, device) if device else self._PRNGkey
            batch_blocks = min(_MAX_BATCH_BLOCKS, _MAX_BATCH_SIZE // block_size)
            end = start + size
            parts = []
            while start < end:
                seq_id, offset = divmod(start, block_size)
                batch_end = min(end, (seq_id + batch_blocks) * block_size)
                batch_size = batch_end - start
                num_seqs = (offset + batch_size + block_size - 1) // block_size
                parts.append(self._jit_generate(
                    key,
                    jnp.uint32(seq_id & 0xffffffff),
                    jnp.uint32(seq_id >> 32),
                    jnp.int32(offset),
                    num_seqs,
                    batch_size,
                    block_size,
                    self.dtype,
                ))
                start = batch_end
            return parts[0] if len(parts) == 1 else jnp.concatenate(parts)
