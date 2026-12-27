import jax
import jax.numpy as jnp
import numpy as np
import pytest

from atmo3.parallel_rng import Parallel_rng


@pytest.mark.parametrize("start", [3, 2**31 - 5, (2**32 - 1) * 8 + 5])
def test_partition_independence_with_x64_disabled(start):
    with jax.enable_x64(False):
        rng = Parallel_rng(seedkey=42, nsub=8)
        whole = rng.generate(start=start, size=35)
        pieces = jnp.concatenate([
            rng.generate(start=start, size=2),
            rng.generate(start=start + 2, size=13),
            rng.generate(start=start + 15, size=20),
        ])
        np.testing.assert_array_equal(whole, pieces)
        assert not jax.config.read('jax_enable_x64')


def test_batch_boundaries_and_seeds(monkeypatch):
    import atmo3.parallel_rng as parallel_rng

    monkeypatch.setattr(parallel_rng, '_MAX_BATCH_SIZE', 24)
    monkeypatch.setattr(parallel_rng, '_MAX_BATCH_BLOCKS', 3)
    rng = Parallel_rng(seedkey=42, nsub=8)
    whole = rng.generate(start=5, size=60)
    pieces = jnp.concatenate([
        rng.generate(start=5, size=19),
        rng.generate(start=24, size=41),
    ])
    np.testing.assert_array_equal(whole, pieces)
    np.testing.assert_array_equal(whole, rng.generate(start=5, size=60))
    rng.set_seedkey(1)
    assert not np.array_equal(whole, rng.generate(start=5, size=60))


@pytest.mark.parametrize("impl", ['threefry2x32', 'rbg', 'unsafe_rbg'])
def test_partition_independence_for_key_implementations(impl):
    rng = Parallel_rng(seedkey=jax.random.key(42, impl=impl), nsub=8)
    whole = rng.generate(start=0, size=32)
    pieces = jnp.concatenate([
        rng.generate(start=0, size=8),
        rng.generate(start=8, size=24),
    ])
    np.testing.assert_array_equal(whole, pieces)


def test_multi_device_sharding_matches_single_device():
    devices = jax.local_devices(backend='cpu')
    if len(devices) < 4:
        pytest.skip('requires four local CPU devices')

    size = 1024
    results = []
    for num_devices in (1, 2, 4):
        mesh = jax.sharding.Mesh(np.array(devices[:num_devices]), ('samples',))
        sharding = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec('samples'))
        shards = []
        for device, (local_slice,) in sharding.addressable_devices_indices_map((size,)).items():
            start, end, _ = local_slice.indices(size)
            with jax.default_device(device):
                rng = Parallel_rng(seedkey=42, nsub=128)
                rng.set_seedkey(3)
                shards.append(rng.generate(start=start, size=end - start))
        results.append(jax.make_array_from_single_device_arrays((size,), sharding, shards))

    for result in results[1:]:
        np.testing.assert_array_equal(np.asarray(results[0]), np.asarray(result))


def test_cross_block_correlations():
    block_size = 8192
    rng = Parallel_rng(seedkey=42, nsub=block_size, force_no_gpu=True)
    segments = [
        rng.generate(start=0, size=16 * block_size),
        rng.generate(start=(2**32 - 16) * block_size, size=32 * block_size),
    ]
    segments.extend(
        rng.generate(start=((i + 2) * 2**32) * block_size, size=block_size)
        for i in range(16)
    )
    blocks = np.concatenate([np.asarray(segment) for segment in segments]).reshape(-1, block_size)
    # Seven standard errors leaves room for all 2016 block pairs.
    limit = 7 / np.sqrt(block_size)
    for values in (blocks, blocks**2):
        correlations = np.corrcoef(values)
        assert np.max(np.abs(correlations[np.triu_indices(len(blocks), k=1)])) < limit


def test_high_block_ids_and_bounds():
    rng = Parallel_rng(seedkey=42, nsub=8)
    low = rng.generate(start=0, size=8)
    high = rng.generate(start=2**32 * 8, size=8)
    assert not np.array_equal(low, high)
    assert rng.generate(start=(2**64 - 1) * 8, size=1).shape == (1,)
    with pytest.raises(ValueError, match='block ID'):
        rng.generate(start=2**64 * 8, size=1)
    with pytest.raises(ValueError, match='block ID'):
        rng.generate(start=2**64 * 8 - 1, size=2)


def test_block_size_cap(monkeypatch):
    import atmo3.parallel_rng as parallel_rng

    monkeypatch.setattr(parallel_rng, '_MAX_BLOCK_SIZE', 8)
    capped = Parallel_rng(seedkey=42, nsub=16).generate(start=3, size=20)
    uncapped = Parallel_rng(seedkey=42, nsub=8).generate(start=3, size=20)
    np.testing.assert_array_equal(capped, uncapped)


def test_invalid_arguments_and_empty_output():
    rng = Parallel_rng(nsub=8)
    assert rng.generate(start=2**70, size=0).shape == (0,)
    for kwargs in ({'start': -1}, {'size': -1}, {'dist': 'uniform'}):
        with pytest.raises(ValueError):
            rng.generate(**kwargs)
    with pytest.raises(ValueError, match='nsub'):
        Parallel_rng(nsub=0)
    with jax.enable_x64(False), pytest.raises(ValueError, match='float64'):
        Parallel_rng(nsub=8, dtype=jnp.float64).generate()


def test_float64_when_x64_enabled():
    with jax.enable_x64():
        samples = Parallel_rng(nsub=8, dtype=jnp.float64).generate(size=9)
        assert samples.dtype == jnp.float64
        assert jax.config.read('jax_enable_x64')


def test_cpu_device_and_normal_distribution():
    rng = Parallel_rng(seedkey=42, nsub=1024, force_no_gpu=True)
    samples = rng.generate(start=0, size=65536)
    assert samples.device.platform == 'cpu'
    assert abs(float(jnp.mean(samples))) < 0.03
    assert abs(float(jnp.std(samples)) - 1) < 0.03
