# GPU-Accelerated Head Tracking: SAD Template Matching with CUDA (SIMT)

**Advanced Computer Architecture – Integrating Project, 1st Term SY 2026-2027**
Data-level parallelism project (GPU/CUDA, SIMT)

| | |
|---|---|
| Students | Reuchlin Charles Faustino, Christian Gerard Felipe, Kellie Kaw |
| Course / instructor | Advanced Computer Architecture, De La Salle University (Roger Luis Uy) |
| Platform | Kaggle notebook, Tesla T4 (CC 7.5, 40 SMs, 15 GB, 320.1 GB/s theoretical), CUDA 13.0 / nvcc 13.0, driver 580.178.04 |
| CPU baseline machine | Intel Xeon @ 2.00 GHz, 4 vCPUs, AVX-512, g++ 13.3.0 (baseline is single-threaded) |
| Date of final run | 1 December 2026 |
| Source | `Head_Tracking_CUDA_SAD_Kaggle_T4_completed.ipynb` (all `.h/.cpp/.cu` files are written by `%%writefile` cells) |

> **Note on sources.** Every number below comes from one complete run of the notebook (241 expected result rows, all verified against the sequential result before timing). Run-to-run, some timings move by up to about 2x, so only large differences should be trusted.

---
---

# PART 1 – QUICK SUMMARY (one screen per item)

---

## 1.1 Input

* **Frame**: synthetic 8-bit grayscale image (default 1280x720; also 640x480 and 1920x1080): noise texture, small sensor noise (-3..+4), deterministic (hash-based), so every run is reproducible.
* **Template**: a 64x64 patch cut from the same frame at a **known true position** (640, 307 at R=64).
* **Search window**: (2R+1) x (2R+1) candidate positions around the last known position; R = 16, 32, 64, 128 (1,089 to 66,049 candidates).
* **Second input (preprocessing kernel)**: random BGR image, 640x480 / 1280x720 / 1920x1080.

---

## 1.2 Process

* **Template matching by Sum of Absolute Differences (SAD)**: `SAD = Σ |frame − template|` over 64x64 = 4,096 pixels, evaluated at every candidate.
* **Parallelization (SIMT)**: candidates are independent, so one CUDA thread (or block) scores one candidate. Best match = lowest SAD, chosen with `atomicMin` on a packed 64-bit key `(SAD << 32) | index` (ties → lowest index, so CPU and GPU return the identical key).
* **Eight GPU versions**: `plain` → `ver2` (grid-stride) → `ver3` (prefetch) → `ver4` (+page creation) → `ver5` (+mem advise) → `const` (template in constant memory) → `shared+const` (shared-memory tile) → `block+reduce` (one block per candidate, tree reduction).
* **Second kernel**: BGR → grayscale, one thread per pixel (memory-bound, used for bandwidth analysis).
* **Stays sequential**: camera capture, first face detection, template update, tracking-lost logic, smoothing, WebSocket link, rendering (not implemented in this project; see 1.4).

---

## 1.3 Output

* The best match position (x, y) and its SAD, verified against the sequential result and the known truth (PASS/FAIL, non-zero exit code on FAIL).
* Timing per frame: **kernel only** (cudaEvent) and **whole frame pipeline** (host write + copy/prefetch + kernel + result read), mean and standard deviation over 100 timed runs after 10 warm-ups.
* Files: `results_*.csv`, `RESULTS.md`, `time_vs_R.png`.
* **Headline**: best version `shared+const` is **18.3x** (R=64) and **27.5x** (R=128) faster than sequential `-O2` for the kernel alone, and **10.0x / 20.6x** for the whole frame. Against the stronger `-O3 -march=native` baseline: **13.2x / 20.2x** (kernel) and **7.2x / 15.1x** (whole frame).

---

## 1.4 What is not working / not done

1. **Not part of this project (future integration)**: webcam capture, face detector that makes the first template, tracking-lost logic, smoothing, WebSocket link to `desktop-vr`. The matcher is only a proof-of-concept module on synthetic data.
2. **Small search windows lose the speedup.** At R=16 the whole-frame pipeline is slower than the C program for every GPU version except `block+reduce` (1.2x vs `-O2`; 0.8x vs `-O3`, i.e. slower than C).
3. **`ver5` (mem-advise) is the slowest whole-frame version**: 3.48 ms at R=64 vs 0.84 ms for `ver4`, with 6,751 CPU page faults (vs 1). Cause not isolated (advice and "no copy-back" were changed together).
4. **Unified Memory versions are noisy.** Two outliers are excluded from conclusions: `ver2` at R=32 (1.75 ms, sd 1.70) and `ver3` at 640x480 (3.80 ms).
5. **`block+reduce` degrades at large R and large blocks** (1.89 ms at R=128; 1.76 ms with 1024 threads).
6. **Several "What if" experiments were not run** (removing ReadMostly; template in global memory for `shared`; `__shfl_down_sync` reduction; constant-memory template for `block`; R=8; Windows). Answers for these are marked as predictions in the notebook.
7. **No profiler counters** for shared-memory bank conflicts, atomics cost, or occupancy; explanations for `shared`/`block` behaviour are consistent with the numbers but not proven.
8. **Benchmark limits**: random-noise frames (no real faces/lighting/motion), fixed 64x64 template, one scale, one run on one shared cloud T4, single-thread CPU baseline (a 4-thread CPU version would narrow the gap).

---

## 1.5 Execution – sequential mode

```bash
g++ -O2 C_sad.cpp -o C_sad_O2
g++ -O3 -march=native C_sad.cpp -o C_sad_O3
./C_sad_O2 1280 720 64 0        # W H R loope(0 = auto)
./C_sad_O3 1280 720 64 0
```

* Three nested loops: candidates (dy, dx) → template rows → template columns; one thread of the CPU.
* Verified: best position **(640, 307) = truth → PASS**.
* Time per frame, 1280x720:

| R | Candidates | C `-O2` (ms) | C `-O3 -march=native` (ms) |
|--:|--:|--:|--:|
| 16 | 1,089 | 0.2400 | 0.1639 |
| 32 | 4,225 | 0.9509 | 0.6768 |
| 64 | 16,641 | 3.4355 | 2.4733 |
| 128 | 66,049 | 13.7302 | 10.0903 |

---

## 1.6 Execution – parallel mode

```bash
nvcc -O2 -arch=native -Wno-deprecated-gpu-targets CUDA_shared.cu -o CUDA_shared
./CUDA_shared 1280 720 64 256 100 -     # W H R threads iters csv
# same pattern for CUDA_plain, ver2, ver3, ver4, ver5, const, block
```

* Every run: **verify (GPU key == CPU key == truth) → 10 warm-ups → 100 timed runs**, key re-checked on every timed run.
* Best version at R=64, 256 threads/block: `shared+const` = **0.1876 ms kernel / 0.3442 ms whole frame**.

| R | Best version | Kernel (ms) | Whole frame (ms) |
|--:|---|--:|--:|
| 16 | `block+reduce` | 0.0437 | 0.1978 |
| 32 | `shared+const` | 0.0783 | 0.2280 |
| 64 | `shared+const` | 0.1876 | 0.3442 |
| 128 | `shared+const` | 0.4997 | 0.6661 |

---

## 1.7 Result presentation

| R | Kernel only vs `-O2` | Kernel only vs `-O3` | Whole frame vs `-O2` | Whole frame vs `-O3` |
|--:|--:|--:|--:|--:|
| 16 | 5.5x (`block`) | 3.8x (`block`) | 1.2x (`block`) | 0.8x (`block`) |
| 32 | 12.1x | 8.6x | 4.2x | ≈3.0x |
| 64 | 18.3x | 13.2x | 10.0x | 7.2x |
| 128 | 27.5x | 20.2x | 20.6x | 15.1x |

(Speedup = sequential time / GPU time; best version per R. Whole-frame vs `-O3` is computed as `-O3` time ÷ pipeline time: R=32 0.6768/0.2280 = 3.0, R=64 2.4733/0.3442 = 7.2, R=128 10.0903/0.6661 = 15.1.)

**Key messages**

1. Speedup grows with R (more candidates keep the GPU busy); at R=16 there are too few candidates for 40 SMs.
2. Transfers matter: at R=64 only 10.0x of the 18.3x survives in the whole frame.
3. Memory handling mattered more than kernel tuning: replacing Unified Memory with explicit pinned copies cut the whole frame from 0.84 ms (`ver3`) to 0.34 ms (`shared+const`).
4. Prefetch (`ver3`) was the one Unified Memory technique that mattered (kernel 3.2x faster than `ver2`); page creation did nothing; mem-advise made the frame ~4x slower.
5. BGR→gray kernel reaches 191–227 GB/s (60–71 % of 320.1 GB/s) → memory-bound.
6. At 30 fps the camera gives 33 ms per frame; the sequential search already fits (3.4 ms at R=64), so the GPU's value here is **headroom** for larger searches, more templates or higher resolution (Amdahl's law).

Figure: `time_vs_R.png` (log-log plot of time vs R, all versions). Full tables: `RESULTS.md`.

---
---

# PART 2 – README (sections in reverse order: Final Report → Proposal)

---
---

# SECTION A – FINAL REPORT

---

## A.1 Abstract

Head-coupled-perspective ("fishtank VR") displays redraw a 3D scene from the viewer's head position, so the head tracker must answer within a frame or two. This project parallelizes the core of a template-based head tracker, **sum-of-absolute-differences (SAD) template matching**, on a GPU using CUDA (SIMT). A 64x64 template is compared with every position in a (2R+1)² search window; the candidates are independent, which maps naturally to one thread (or block) per candidate. Eight CUDA implementations are compared with a sequential C baseline built with `-O2` and with `-O3 -march=native`. All GPU results are verified against the sequential result before timing. On a Tesla T4 the best version (`shared+const`) is 18.3x (R=64) and 27.5x (R=128) faster than sequential `-O2` for the kernel, and 10.0x and 20.6x faster for the whole frame including host-to-device transfer; against the stronger `-O3 -march=native` baseline the whole-frame speedups are 7.2x and 15.1x. The study also shows that frame transfer and Unified Memory handling, not the kernel, dominate the end-to-end time once the kernel is fast, and that the best parallel design depends on the search size.

## A.2 Description of the project

### A.2.1 Inputs

* Synthetic frames (noise texture + small sensor noise, deterministic hash), sizes 640x480, 1280x720, 1920x1080.
* 64x64 template cut from the frame at a known position `(tx, ty) = (x0 + R/2, y0 − R/3)`, where `(x0, y0)` is the window centre.
* Search radius R ∈ {16, 32, 64, 128}.
* Block size ∈ {32, 64, 128, 256, 512, 1024} threads (Experiment C).
* BGR image for the preprocessing kernel.

### A.2.2 Process

1. **Sequential full search** (`cpu_match`): for each candidate compute SAD and keep the lowest packed key.
2. **Parallel full search** (CUDA): same computation with the candidates distributed across threads/blocks.
3. **Reduction to one answer**: `atomicMin` on the packed 64-bit key `(SAD << 32) | index`. Max SAD = 4096 x 255 = 1,044,480 fits in 32 bits; ties go to the lowest index, so CPU and GPU produce the same key.
4. **Preprocessing**: BGR → gray, integer arithmetic `(114B + 587G + 299R) / 1000`, byte-exact against the CPU.

### A.2.3 Outputs

Best position and SAD (verified), per-frame time (kernel and pipeline), CSV files, tables, plot, `RESULTS.md`.

## A.3 Parallel algorithms implemented

| Version | Kernel design | Memory strategy | Idea |
|---|---|---|---|
| `plain` | 2D grid of 2D blocks, 1 thread = 1 candidate | `cudaMallocManaged`, on-demand page migration | Baseline GPU port |
| `ver2` | 1D grid-stride loop over candidates (≤ one wave of resident blocks) | Unified Memory | Grid size independent of window size |
| `ver3` | same as ver2 | + `cudaMemPrefetchAsync` of the frame before every launch | Kernel no longer stalls on page faults |
| `ver4` | same | + page creation (prefetch frame to CPU before host writes; prefetch result to GPU; copy back after) | Remove CPU page faults |
| `ver5` | same | + `cudaMemAdvise` (PreferredLocation = CPU, ReadMostly); only the result is prefetched back | Hint the driver about read-only frame |
| `const` | 2D, thread per candidate | Explicit: pinned host buffer, `cudaMalloc`, `cudaMemcpyAsync`; **template in `__constant__`** | Warp reads the same template pixel → broadcast |
| `shared+const` | 2D tile of candidates; block loads a (BX+63)x(BY+63) frame tile into `__shared__` once (79x79 B for 16x16), `__syncthreads()` | Explicit + constant template | ~24 global loads/candidate instead of 4,096 (~170x fewer) |
| `block+reduce` | **one block per candidate**; threads split the 4,096 pixels; shared-memory tree reduction; one `atomicMin` per candidate | Explicit, template in global memory | Fills the GPU when R is small |
| `prep` | grid-stride, one thread per pixel | Explicit, pinned | Memory-bound kernel for bandwidth analysis |

Common design points: shared header `sad_common.h` (scene, CPU reference, CSV) and `cuda_common.h` (device query, verification, timing, CSV); each version file contains only its kernel and four hooks (`setup`, `before`, `launch`, `after`). Candidates whose window leaves the frame are skipped (CPU `continue`, GPU `return`); in `shared` the early return is placed *after* `__syncthreads()`.

## A.4 Execution-time comparison: sequential vs parallel

### A.4.1 Kernel only (ms), 1280x720, 256 threads per block

| | C -O2 | C -O3 native | plain | ver2 | ver3 | ver4 | ver5 | const | shared+const | block+reduce |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R=16 (1,089) | 0.2400 | 0.1639 | 0.5546 | 0.4746 | 0.1943 | 0.1859 | 0.1938 | 0.1304 | 0.1005 | **0.0437** |
| R=32 (4,225) | 0.9509 | 0.6768 | 0.7476 | 1.7518* | 0.1003 | 0.0939 | 0.0942 | 0.0974 | **0.0783** | 0.1296 |
| R=64 (16,641) | 3.4355 | 2.4733 | 1.0238 | 0.7227 | 0.2225 | 0.2067 | 0.2040 | 0.3032 | **0.1876** | 0.5242 |
| R=128 (66,049) | 13.7302 | 10.0903 | 2.2043 | 1.0038 | 0.6573 | 0.6577 | 0.6570 | 0.6435 | **0.4997** | 1.8942 |

\* outlier (a few very slow runs; sd 1.70 ms).

### A.4.2 Whole frame pipeline (ms): host write + copy/prefetch + kernel + result read

| | C -O2 | C -O3 native | plain | ver2 | ver3 | ver4 | ver5 | const | shared+const | block+reduce |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R=16 | 0.2400 | 0.1639 | 1.0922 | 0.9823 | 0.8143 | 0.8715 | 3.9400 | 0.2891 | 0.2558 | **0.1978** |
| R=32 | 0.9509 | 0.6768 | 1.1438 | 2.1548* | 0.7003 | 0.7547 | 3.3619 | 0.2508 | **0.2280** | 0.2944 |
| R=64 | 3.4355 | 2.4733 | 1.4571 | 1.1612 | 0.8385 | 0.8419 | 3.4804 | 0.4622 | **0.3442** | 0.6831 |
| R=128 | 13.7302 | 10.0903 | 2.7654 | 1.6741 | 1.2951 | 1.3041 | 3.8986 | 0.8077 | **0.6661** | 2.0619 |

The sequential columns are search time only; the GPU pipeline also includes writing and moving the frame, so the comparison slightly favours the C program.

### A.4.3 Speedup of kernel only vs C `-O2` (x)

| | plain | ver2 | ver3 | ver4 | ver5 | const | shared+const | block+reduce |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| R=16 | 0.4 | 0.5 | 1.2 | 1.3 | 1.2 | 1.8 | 2.4 | **5.5** |
| R=32 | 1.3 | 0.5 | 9.5 | 10.1 | 10.1 | 9.8 | **12.1** | 7.3 |
| R=64 | 3.4 | 4.8 | 15.4 | 16.6 | 16.8 | 11.3 | **18.3** | 6.6 |
| R=128 | 6.2 | 13.7 | 20.9 | 20.9 | 20.9 | 21.3 | **27.5** | 7.2 |

### A.4.4 Speedup of kernel only vs C `-O3 -march=native` (x)

| | plain | ver2 | ver3 | ver4 | ver5 | const | shared+const | block+reduce |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| R=16 | 0.3 | 0.3 | 0.8 | 0.9 | 0.8 | 1.3 | 1.6 | **3.8** |
| R=32 | 0.9 | 0.4 | 6.8 | 7.2 | 7.2 | 6.9 | **8.6** | 5.2 |
| R=64 | 2.4 | 3.4 | 11.1 | 12.0 | 12.1 | 8.2 | **13.2** | 4.7 |
| R=128 | 4.6 | 10.1 | 15.3 | 15.3 | 15.4 | 15.7 | **20.2** | 5.3 |

### A.4.5 Speedup of the whole frame pipeline vs C `-O2` (x)

| | plain | ver2 | ver3 | ver4 | ver5 | const | shared+const | block+reduce |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| R=16 | 0.2 | 0.2 | 0.3 | 0.3 | 0.1 | 0.8 | 0.9 | **1.2** |
| R=32 | 0.8 | 0.4 | 1.4 | 1.3 | 0.3 | 3.8 | **4.2** | 3.2 |
| R=64 | 2.4 | 3.0 | 4.1 | 4.1 | 1.0 | 7.4 | **10.0** | 5.0 |
| R=128 | 5.0 | 8.2 | 10.6 | 10.5 | 3.5 | 17.0 | **20.6** | 6.7 |

### A.4.6 Standard deviation, kernel only (ms)

| | C -O2 | C -O3 | plain | ver2 | ver3 | ver4 | ver5 | const | shared+const | block+reduce |
|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| R=16 | 0.0210 | 0.0134 | 0.3286 | 0.2913 | 0.0297 | 0.0009 | 0.0071 | 0.0014 | 0.0010 | 0.0006 |
| R=32 | 0.1374 | 0.0985 | 0.3995 | 1.6961 | 0.0174 | 0.0005 | 0.0005 | 0.0018 | 0.0005 | 0.0043 |
| R=64 | 0.1682 | 0.1012 | 0.1573 | 0.2638 | 0.0304 | 0.0005 | 0.0008 | 0.0012 | 0.0011 | 0.0004 |
| R=128 | 0.3662 | 0.4470 | 0.3641 | 0.0386 | 0.0017 | 0.0026 | 0.0017 | 0.0608 | 0.0078 | 0.1042 |

(These are spreads *within* one run. Between separate runs the same program can differ much more, e.g. `ver3` at R=64 took 0.22, 0.32, 0.36 and 0.46 ms in four different runs.)

### A.4.7 Effect of block size, kernel only (ms), 1280x720, R=64

| | 32 | 64 | 128 | 256 | 512 | 1024 |
|---|--:|--:|--:|--:|--:|--:|
| plain | 1.0044 | 1.4041 | 1.0764 | 0.9968 | 0.8703 | 0.7816 |
| ver2 | 0.8476 | 0.7355 | 0.7048 | 0.6652 | 0.7685 | 0.6386 |
| ver3 | 0.2289 | 0.2431 | 0.2271 | 0.3224 | 0.3355 | 0.4571 |
| ver4 | 0.1963 | 0.2382 | 0.2077 | 0.2789 | 0.2910 | 0.4451 |
| ver5 | 0.2720 | 0.3161 | 0.2059 | 0.3552 | 0.3350 | 0.5229 |
| const | 0.5011 | 0.5463 | 0.2918 | 0.3900 | 0.3024 | 0.4089 |
| shared+const | 0.1843 | 0.1798 | **0.1625** | 0.2197 | 0.2370 | 0.3391 |
| block+reduce | 0.4607 | 0.4299 | **0.4080** | 0.6205 | 1.0291 | 1.7626 |

128 threads is best or within about 10 % of best for 7 of 8 versions (`plain` is the exception). Differences below about 15 % are within run-to-run noise.

### A.4.8 Effect of frame size, R=64, 256 threads per block (ms)

| Size | Metric | C -O2 | C -O3 | plain | ver2 | ver3 | ver4 | ver5 | const | shared+const | block+reduce |
|---|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|--:|
| 640x480 | kernel | 3.4014 | 2.7940 | 0.6502 | 0.5681 | 3.7972* | 0.2054 | 0.2072 | 0.2120 | 0.1136 | 0.3794 |
| 1280x720 | kernel | 3.4168 | 2.5676 | 0.8423 | 0.6695 | 0.3641 | 0.3693 | 0.4150 | 0.3898 | 0.1984 | 0.5499 |
| 1920x1080 | kernel | 3.8375 | 2.6687 | 1.0527 | 0.8386 | 0.2136 | 0.2119 | 0.3158 | 0.4232 | 0.2280 | 0.6387 |
| 640x480 | pipeline | 3.4014 | 2.7940 | 0.9902 | 0.9416 | 4.1683* | 0.5919 | 1.4214 | 0.2715 | 0.1772 | 0.4381 |
| 1280x720 | pipeline | 3.4168 | 2.5676 | 1.2174 | 1.1065 | 0.9975 | 1.0208 | 3.9611 | 0.5435 | 0.3549 | 0.7060 |
| 1920x1080 | pipeline | 3.8375 | 2.6687 | 1.5058 | 1.3914 | 1.3126 | 1.3131 | 7.7450 | 0.7984 | 0.5969 | 1.0461 |

\* outlier. The C time barely changes with frame size (it only reads the search window); the GPU pipeline grows with frame size because the frame must be written and moved.

### A.4.9 Preprocessing kernel: BGR → grayscale (theoretical bandwidth 320.1 GB/s)

| Size | C -O2 (ms) | C -O3 (ms) | GPU kernel (ms) | GPU kernel + transfers (ms) | Effective GB/s | % of peak | Speedup kernel vs -O2 | Speedup with transfers vs -O2 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| 640x480 | 0.453 | 0.225 | 0.010 | 0.125 | 118.5 | 37.0 | 43.6x | 3.6x |
| 1280x720 | 1.235 | 0.658 | 0.016 | 0.323 | 227.2 | 71.0 | 76.1x | 3.8x |
| 1920x1080 | 2.764 | 1.504 | 0.043 | 0.719 | 191.4 | 59.8 | 63.8x | 3.8x |

Block size at 1920x1080: 128 → 189 GB/s, 256 → 191 GB/s, 512 → 195 GB/s, 1024 → 187 GB/s (under 5 % difference, as expected for a memory-bound kernel).

### A.4.10 Unified Memory profile (nsys, 31 frame steps, R=64)

| Version | GPU page faults | CPU page faults | Data moved to device |
|---|--:|--:|--:|
| plain | 3,644 | 147 | 10.5 MB |
| ver2 | 2,007 | 369 | 10.5 MB |
| ver3 | 283 | 187 | 29.3 MB |
| ver4 | 0 | 1 | not recorded (28.7 MB extra copy-back traffic over 31 frames) |
| ver5 | not recorded | 6,751 | not recorded |

## A.5 Analysis

1. **Best version depends on R.** `block+reduce` wins at R=16 (0.044 ms kernel; one block per candidate gives 1,089 blocks, enough to keep the GPU busy). `shared+const` wins at R=32–128 because a block loads the pixels its candidates share once.
2. **Speedup grows with R.** For the best version vs `-O2`: 5.5x → 12.1x → 18.3x → 27.5x. At small R the T4 (40,960 resident threads) is under-filled; at R=128 (66,049 candidates) it is not.
3. **Fair baseline.** `-O3 -march=native` is 1.4–1.5x faster than `-O2` (the compiler already uses SIMD; at R=64 the `-O2` program does about 20 billion pixel comparisons per second on one core), so the `-O3` speedups (13.2x / 20.2x kernel) are the honest headline.
4. **Transfers eat the speedup.** `shared+const`: 18.3x → 10.0x at R=64 and 27.5x → 20.6x at R=128 (vs `-O2`). At 1280x720, 44 % of its frame time (0.20 of 0.35 ms) is outside the search; at 1920x1080 it is 62 %.
5. **Unified Memory techniques.** Grid-stride (`ver2`) helped a little; prefetch (`ver3`) mattered (kernel 3.2x faster, whole frame 28 % faster); page creation (`ver4`) gave nothing measurable; mem-advise (`ver5`) cost ~4x in whole-frame time. Explicit pinned copies beat all Unified Memory versions for the whole frame (0.34 ms vs 0.84 ms at R=64).
6. **Kernel optimizations over `ver3`**: `shared+const` is only 1.2–1.3x faster than `ver3` at R=32–128; `const` alone gave no clear gain (0.30 vs 0.22 ms at R=64; flips between experiments).
7. **Memory-bound kernel.** BGR→gray reaches 60–71 % of peak bandwidth; with copies included the speedup falls from 44–76x to ~3.8x (2.1x vs `-O3` at 1080p), so GPU conversion is only worthwhile because the frame must go to the GPU for the matcher anyway.
8. **Amdahl's law.** The camera, first detection, template update, tracking-lost check, smoothing, networking and drawing remain sequential and were not measured. A 30 fps camera gives 33 ms/frame; the sequential search takes 3.4 ms (R=64) and 13.7 ms (R=128), so at these sizes the GPU does not make the tracker faster end-to-end. Its value is headroom: a 4x larger search (R=256) would take roughly 55 ms sequentially (extrapolation, not measured), and the same budget can buy several templates, several scales or higher resolution.

## A.6 Verification

* Sequential program finds the true position `(640, 307)` (SAD ≈ 8,000 from noise alone; wrong positions are around 350,000 by estimate for random data).
* Every CUDA run checks `GPU key == CPU key` and `position == truth` **before** timing, and again on **every** timed run; a mismatch prints FAIL and stops the cell. CSV rows are written only after PASS.
* All 241 expected result rows were present and verified.

## A.7 Limitations and future work

See Part 1, section 1.4. Planned next steps: multi-threaded and AVX-512 CPU baseline for a fairer comparison; real webcam frames with lighting change and motion; first-detection + template update + tracking-lost logic; multi-scale/multi-template search to use the GPU headroom; test the untested "What if" items; profile `shared` and `block` with Nsight Compute; integrate with the `desktop-vr` display library over WebSocket.

## A.8 How to reproduce

1. Open the notebook on Kaggle with a GPU accelerator (T4).
2. Run cells in order; Experiments A, B, C and D once each (A ≈ 1 min, B a few minutes).
3. The last cells read `results_*.csv` and print all tables, write `RESULTS.md` and `time_vs_R.png`.
4. Commit to GitHub: notebook, extracted source files, CSVs, `RESULTS.md`, `time_vs_R.png`, this README.

**Suggested repository layout**

```
/src        sad_common.h  cuda_common.h  C_sad.cpp  C_gray.cpp
            CUDA_plain.cu CUDA_ver2.cu CUDA_ver3.cu CUDA_ver4.cu CUDA_ver5.cu
            CUDA_const.cu CUDA_shared.cu CUDA_block.cu CUDA_prep.cu
/notebook   Head_Tracking_CUDA_SAD_Kaggle_T4_completed.ipynb
/results    results_R.csv results_block.csv results_frame.csv results_prep.csv
            RESULTS.md time_vs_R.png
README.md
```

---
---

# SECTION B – PROJECT PROPOSAL

## B.0 Abstract

We propose a GPU/CUDA (SIMT) implementation of **SAD template matching for head tracking**, as a proof-of-concept module of a planned head-coupled-perspective ("fishtank VR") display. The template is compared with every candidate position in a search window around the last known head position; candidates are independent and map to CUDA threads and blocks. We will compare a sequential C implementation with several CUDA versions and report execution time per frame, speedup, and the effect of memory handling.

## B.1 Description of the proposed project

### B.1.a Inputs

* Video frames (for the proof of concept: synthetic grayscale frames with a known planted template position; later: webcam frames, 1280x720).
* A 64x64 face template.
* The last known head position and a search radius R.

### B.1.b Proposed process

**i. Processes parallelized with SIMT (CUDA)**

* SAD evaluation of all (2R+1)² candidates (4,096 absolute differences each).
* Reduction to the best (lowest SAD) candidate via `atomicMin` on a packed key.
* BGR → grayscale conversion (one thread per pixel).

**ii. Existing implementations / related work and how this differs**

* Template matching with SAD/normalized correlation is a standard technique in computer vision (Brunelli, *Template Matching Techniques in Computer Vision*), and is available in CPU libraries such as OpenCV (`matchTemplate`).
* Head tracking for desktop VR displays has been done with low-cost hardware (J. C. Lee, Wiimote head tracking) and rendered with off-axis (generalized) perspective projection (Kooima).
* Typical CPU implementations run the search sequentially or with a few threads; ours exposes the independence of candidates to thousands of GPU threads and studies how memory handling (Unified Memory vs explicit copies, shared and constant memory) changes the end-to-end latency, which is what matters for a tracker that handles one frame at a time.

**iii. Plan to parallelize**

1. Write a sequential C reference with a packed key `(SAD << 32) | index` so CPU and GPU results must be bit-identical.
2. Port to CUDA: one thread per candidate (2D grid); then a grid-stride version.
3. Study memory handling with Unified Memory: prefetch, page creation, memory advise.
4. Optimize the kernel: template in constant memory; shared-memory tile for the frame region reused by neighbouring candidates; one block per candidate with a tree reduction for small windows.
5. Add the memory-bound BGR→gray kernel and analyse bandwidth against the theoretical value.
6. Measure with R, block size and frame size sweeps; always verify before timing.

**iv. Processes that will not be parallelized**

Camera capture, first face detection (creates the first template), template update, tracking-lost logic, smoothing, WebSocket link to the `desktop-vr` library, and rendering. Their effect on the end-to-end speedup is discussed with Amdahl's law.

### B.1.c Outputs

* The best match position (x, y) and its SAD for every frame.
* Execution time per frame (sequential vs parallel; kernel only and whole pipeline), speedups, tables and plot.
* Source code, discussion of the parallel algorithms, and execution-time comparison on GitHub (conference paper optional).

## B.2 Proposed target implementation platform

* **Language / model**: C/C++ and CUDA C++ (SIMT), compiled with nvcc.
* **Hardware**: NVIDIA Tesla T4 (Kaggle notebook, CC 7.5) with an Intel Xeon CPU as the sequential baseline.
* **Tools**: cudaEvent timing, `nvidia-smi`, Nsight Systems (`nsys`) for page-fault profiling, g++ (`-O2` and `-O3 -march=native`).

## B.3 References

1. NVIDIA, *CUDA C++ Programming Guide* (memory hierarchy, constant/shared memory, Unified Memory, `cudaMemPrefetchAsync`, `cudaMemAdvise`).
2. D. B. Kirk and W. W. Hwu, *Programming Massively Parallel Processors: A Hands-on Approach*, Morgan Kaufmann.
3. J. L. Hennessy and D. A. Patterson, *Computer Architecture: A Quantitative Approach*, Morgan Kaufmann (data-level parallelism, GPUs, Amdahl's law).
4. M. Harris, "Optimizing Parallel Reduction in CUDA," NVIDIA.
5. NVIDIA Developer Blog, "Unified Memory for CUDA Beginners" and "Maximizing Unified Memory Performance in CUDA."
6. R. Brunelli, *Template Matching Techniques in Computer Vision: Theory and Practice*, Wiley, 2009.
7. J. C. Lee, "Head Tracking for Desktop VR Displays using the Wii Remote," 2007.
8. R. Kooima, "Generalized Perspective Projection," 2008.
9. Advanced Computer Architecture course notes and the 2025 CUDA tutorial notebook (Roger Luis Uy), De La Salle University.


---
---

# END OF DOCUMENT
