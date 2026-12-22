# Phase 5.5 on RTX 3050 Laptop GPU, 6 GB

The original model stays available by default. The Qwen3 option is worth trying for draft review where additional visual detail matters more than latency. Keep a human editor in the loop.

## Timed visual pass

One warm-up shot (MSR-VTT video8829 shot 0) and one timed S6 pass over 11 sampled windows from the complete NPS management documentary. The [reference events](golden/phase5.json) come from its extended described edition aligned to the original picture. The assistant scored matches manually after generation. One point per central event, no partial credit. The road crossing required waiting vehicles too. Other mistakes in a matching sentence can still occur.

| Configuration | Hits | S6 seconds | PyTorch peak MiB | Review holds |
| --- | ---: | ---: | ---: | ---: |
| Phase 4 b762e51 | 1/11 | 41.35 | 2399 | 0 |
| Phase 5 5ee49a3 | 1/11 | 58.80 | 2399 | 0 |
| SmolVLM 256M FP16 | 2/11 | 29.29 | 1246 | 2 |
| SmolVLM 500M FP16 | 0/11 | 33.31 | 1727 | 0 |
| Qwen3-VL 2B NF4 | 4/11 | 87.93 | 2276 | 0 |

Phase 4 used evenly spaced frames from the nine-frame cache, matching its five-frame long-shot budget. Other configurations used adaptive selection. Phase 4 and 5 used Qwen2.5-VL 3B NF4. The three alternatives had the same visual verifier and 30-second context limit. They skipped the separate metadata pass. Their reported warm S6 times include evidence extraction and verification. These are pipeline configurations, so differences cannot be attributed to parameter count alone.

A separate Qwen3 control without CLIP or history scored 4/11 in 97.77 s. Only the wording of the meadow fence caption changed. Single runs cannot establish a timing improvement from adding verification. This test provides no evidence that verification or history improved coverage.

The alternatives received earlier context on just one of the 11 sampled shots. Qwen3 captured the wagon harness, fence, trailer unloading and bison in a field. It misidentified African buffalo and missed gate closure, a blood sample and a tracking collar. CLIP did not flag those errors.

## Fresh end-to-end runs

One process per revision, identical order. Original NPS meadow excerpt with a silent audio bed (50 s) followed by the management documentary with real speech (60 s). The [nine event checks](golden/phase4.json) are the wild and doc subsets. Phase 5.5 used Qwen3-VL 2B for captions and Qwen2.5-VL 3B for text compression. The meadow was also used during candidate screening. Treat all results as development-set coverage, with no precision or generalization claim.

| Configuration | Draft hits | Spoken hits | Wall time from ingest through export | Peak MiB |
| --- | ---: | ---: | ---: | ---: |
| Phase 4 | 5/9 | 3/9 | 292.74 s | 2406 |
| Phase 5 | 6/9 | 4/9 | 328.18 s | 2406 |
| Phase 5.5 | 8/9 | 6/9 | 498.86 s | 4596 |

All six MP4s decoded with FFmpeg. Schedule checks found zero out-of-shot placements. Phase 5.5 recovered the resting herd and stopped vehicles. It missed the rolling bison and dropped the second title card because the sentence was too long. Draft synthesis and scheduling together took 220.2 s in Phase 5.5 versus 55.3 s in Phase 5. Prioritize shorter first drafts and retest before making this the default.

## Local model snapshots

- HuggingFaceTB/SmolVLM-256M-Instruct at d039ab0d4b9311b617e8ffec1d06c8464364aeb3
- HuggingFaceTB/SmolVLM-500M-Instruct at 753c1752602b5e739af7a7fa6947a635051897a3
- Qwen/Qwen3-VL-2B-Instruct at 89644892e4d85e24eaac8bacfd4f463576704203
- openai/clip-vit-base-patch32 at 3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268

See the [README](../README.md) for configuration and benchmark commands.
