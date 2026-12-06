"""Fixed-budget expert/non-expert partition using existing native cache fills."""
from collections import Counter
from math import gcd
from serveloop.weight_cache import HbfWeightCache
from workloads.moe.qwen.issue_policy import DiagnosticPlacement


def descriptor_nonexpert_budget(model,chunk_bytes):
    """Recurring fixed weight slots plus worst single embedding-row footprint.

    Derived from immutable model geometry, not route popularity or measured
    outcomes. This is a diagnostic reservation, not a claim of optimal split.
    """
    recurrent=sum((obj.bytes+chunk_bytes-1)//chunk_bytes for obj in model.memory_objects
                  if obj.kind not in ('expert_weight','embedding'))
    if model.embedding_bytes % model.vocab_size:
        raise ValueError('embedding rows must have integral byte size')
    row=model.embedding_bytes//model.vocab_size
    maximum=(row+chunk_bytes-gcd(row,chunk_bytes)+chunk_bytes-1)//chunk_bytes
    return dict(nonexpert_cache_bytes=(recurrent+maximum)*chunk_bytes,
        recurring_nonexpert_slots=recurrent,maximum_embedding_row_slots=maximum,
        embedding_row_bytes=row,chunk_bytes=chunk_bytes,
        rule='ceil(object bytes/chunk) for recurring non-expert weights + worst aligned embedding-row chunk footprint; no measured route input')


class PartitionedWeightCache:
    """Two cold-start LRUs, disjoint slots, unchanged transfer and pin fences.

    No admission bypass, no preinstall, no future trace knowledge. Both pools
    retain the original HBF read→D2D→HBM install→consume implementation.
    Partition membership is immutable model metadata, not measured popularity.
    """
    def __init__(self, *, begin, capacity, chunk_bytes, geometry, nonexpert_bytes, objects):
        if not 0 < nonexpert_bytes < capacity or nonexpert_bytes % chunk_bytes:
            raise ValueError('partition must contain positive whole slots in both pools')
        self.capacity,self.chunk_bytes=capacity,chunk_bytes
        self.objects=objects
        self.pools={
            'nonexpert':HbfWeightCache(begin=begin,capacity=nonexpert_bytes,chunk_bytes=chunk_bytes,geometry=geometry),
            'expert':HbfWeightCache(begin=begin+nonexpert_bytes,capacity=capacity-nonexpert_bytes,
                                   chunk_bytes=chunk_bytes,geometry=geometry)}

    @property
    def counters(self):
        return sum((p.counters for p in self.pools.values()),Counter())

    def begin_batch(self):
        for pool in self.pools.values():pool.begin_batch()

    def read(self, **kwargs):
        kind=self.objects[kwargs['placed'].object_id].kind
        return self.pools['expert' if kind=='expert_weight' else 'nonexpert'].read(**kwargs)

    def receipt(self):
        receipts={name:pool.receipt() for name,pool in self.pools.items()}
        return dict(policy='role_partitioned_lru',capacity_bytes=self.capacity,chunk_bytes=self.chunk_bytes,
            occupied_bytes=sum(p['occupied_bytes'] for p in receipts.values()),
            resident_chunks=sum(p['resident_chunks'] for p in receipts.values()),
            batch_counters=dict(self.counters),
            cumulative=dict(sum((pool.totals for pool in self.pools.values()),Counter())),
            partitions=receipts,
            partition_rule='expert_weight objects vs all other immutable weight objects; fixed disjoint HBM slot ranges',
            additional_metadata='reuse existing model object kind; two LRU heads rather than one; no duplicate membership table or history; host control runtime is not timed',
            fill_boundary='original immutable object chunks; final partial chunk occupies full slot')


class PartitionedPlacement(DiagnosticPlacement):
    def __init__(self, *, nonexpert_cache_bytes, **kwargs):
        super().__init__(**kwargs)
        if self._weight_cache is None:
            raise ValueError('partition experiment requires HBF-cached weights')
        self._weight_cache=PartitionedWeightCache(begin=self.hbm_cache_begin,
            capacity=self.spec.hbm_model_cache_bytes,chunk_bytes=self.spec.model_load_chunk_bytes,
            geometry=self.hbf_geometry,nonexpert_bytes=nonexpert_cache_bytes,objects=self.objects)
