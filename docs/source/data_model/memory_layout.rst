.. HeavyDB Data Model

==================================
Memory  Layout
==================================

Once data is loaded from disk (see :doc:`./physical_layout`), the higher level memory hierarchies in the `BufferMgr` take over. Data must pass between hierarchies; i.e. data must travel from disk to CPU to GPU, and can not be loaded directly from disk into GPU (note that this design directly mimics the way data is loaded to modern GPUs over the PCI-E bus). Additionally, not all data from CPU is required to be loaded to GPU for a given query. 

Data buffers in the in-memory levels of the BufferMgr hierarchy are backed by `slabs` and managed by the `DataMgr`. Default slab sizes for both CPU and GPU pools are **4 GB** (``default_cpu_slab_size`` / ``default_gpu_slab_size`` in ``Shared/SystemParameters.h``), with minimum slab size **256 MB** and maximum **4 GB** before clamping to the buffer pool size. Slab sizes are configurable via server startup flags; see :doc:`../configuration/index` and :doc:`../runtime/index`.

When a request comes in to allocate memory (e.g. for an input chunk, query parameter, or output buffer) the `DataMgr` will search for the first open space in the slab that can fulfill the request. If the current slab is full, a new slab is allocated. Note that this means utilities like `htop` or `nvtop` may show HeavyDB exhausting all available GPU memory, when in reality memory is still available to the DB from the slab allocations. The `heavysql` commands `\memory_summary`, `\memory_gpu` and `\memory_cpu` show information about allocated slabs and current slab occupancy. 

Internally, slabs are divided into 512 byte pages. Allocations within a slab are aligned to a 512 byte boundary; therefore, all top-level HeavyDB allocations are aligned to 512 bytes.

Buffers within a slab contain access counters to track the last access to the buffer and allow for a last-recently used caching mechanism to evict data from a slab if it is no longer needed. Buffers may also be *pinned* to a slab, preventing them from being evicted.

Reading memory_details
----------------------

When system tables are enabled, each read of
``information_schema.memory_details`` takes a new snapshot. Before taking it,
HeavyDB evicts the table's own cached chunks from CPU and GPU memory. This
keeps a previous read from showing up as a user of memory in the next
snapshot; it does not clear other tables' chunks. The system-table scan runs
on the CPU even when the snapshot reports GPU allocations.
