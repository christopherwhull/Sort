# Sort

CPU / GPU / hybrid sort benchmark for 32-bit keys.

## Algorithms

| `--algo` | Description |
|---|---|
| `cpu` | Parallel LSD radix sort (8-bit digits, write-combining scatter) using all CPU threads |
| `gpu` | CUB `DeviceRadixSort` with chunked in-place merge to fit memory-constrained GPUs |
| `hybrid` | CPU sorts the first N/2 keys while GPU sorts the second N/2 in parallel, then CPU merges |
| `bw` | PCIe bandwidth test: pageable vs pinned memory, H→D, D→H, and D→D |

Key generation and fingerprints are bit-for-bit identical across all three sort modes — the same `--n`/`--type`/`--dist`/`--seed` always produces the same hash regardless of which algorithm sorted it.

## Usage

```
Sort [options]
  --algo <a>         cpu (default), gpu, hybrid, bw
  --n <count>        number of keys; K/M/G suffixes (default 1G = 1,073,741,824)
  --type <t>         u32 (default), i32, f32
  --dist <d>         uniform (default), sorted, reverse, few, equal, nearly
  --seed <s>         random seed (default 1)
  --reps <r>         number of runs (default 1)
  --no-verify        skip order and fingerprint checks

CPU / hybrid:
  --cpu-algo <a>     radix (default), std, par
  --threads <t>      worker threads (default: all logical processors)

GPU / hybrid:
  --chunks <k|auto>  radix-sort chunks to merge (default auto)
  --device <id>      CUDA device (default 0)
```

## Sample output (i7-12700K + RTX 3080, 1G float32 keys)

```
$ Sort --algo cpu --type f32
  sort total      1681.4 ms  = 0.639 G keys/s

$ Sort --algo gpu --type f32
  sort total       141.4 ms  = 7.59 G keys/s

$ Sort --algo bw --reps 5
  pageable (malloc)       best  10.03 GB/s
  pinned (MallocHost)     best  19.38 GB/s
  device memcpy           best 344.61 GB/s
```

## Building

Requires Visual Studio 2022 with the C++ workload and CUDA 12.8 (adjust `CodeGeneration` in `Sort.vcxproj` for other GPU architectures).

```powershell
.\build.ps1
```

Output: `x64\Release\Sort.exe`
