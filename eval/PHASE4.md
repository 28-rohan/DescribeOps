# Phase 4 on an RTX 3050 Laptop GPU (6 GB)

One paired pass over 478 seconds of excerpts, from ingest through MP4. Baseline a85f69e and candidate 866f6a5 used identical inputs. A subsequent fix suppresses identical narration in adjacent windows and keeps the duplicate available for review. The numbers below include the original duplicate.

| Excerpt | Seconds to export 3.5 / 4 | Spoken hits 3.5 / 4 | Draft hits 3.5 / 4 | Events |
| --- | ---: | ---: | ---: | ---: |
| W3C Ian | 567 / 240 | 0 / 0 | 2 / 2 | 4 |
| Gymnastics | 237 / 122 | 1 / 1 | 1 / 1 | 3 |
| NPS meadow | 122 / 65 | 2 / 2 | 2 / 2 | 5 |
| Two men | 87 / 131 | 0 / 1 | 0 / 1 | 1 |
| NPS management | 361 / 251 | 1 / 1 | 3 / 3 | 4 |
| Table tennis | 493 / 423 | 0 / 2 | 0 / 2 | 3 |
| The Great Train Robbery | 136 / 209 | 0 / 0 | 0 / 0 | 5 |
| Total from unrounded times | 2003 / 1440 | 4 / 7 | 8 / 11 | 25 |

The [reference events](golden/phase4.json) are paraphrased from published descriptions, transcripts, captions and a historical synopsis. The assistant scored them manually using the [paired evaluator](phase4.py). Scores measure event coverage. They do not measure precision or listener satisfaction. These clips informed development. No reference was fed to the model.

The speech-heavy Ian and management excerpts had original sound. Five of their eight events lacked a continuous 1.2-second gap. They took 928 and 491 seconds in aggregate. The other five clips had silent beds, taking 1075 and 950 seconds. The conversation clip checks visible interaction only. Feature-length endurance and sustained two-way dialogue with original audio remain untested.

Qwen2.5-VL 3B NF4, WhisperX medium and Kokoro ran locally. Each revision ran Ian in a separate process, the next five clips in table order in one process and the western separately. Wall time excludes Python imports. No repeated timings or confidence intervals. The peak PyTorch allocations were 2408 and 2406 MiB respectively. FFmpeg decoded all 14 exports. One baseline line started before its shot. All candidate lines stayed inside their shots.

## Review priorities

- The call grid replaced an unsupported name. Neither version captured the view transition. The new draft read the calendar behind an update prompt.
- Both versions identified a routine but called parallel bars uneven. Neither captured the mount or landing.
- Table tennis and the end card scored, but the candidate also confused tennis with table tennis and missed the two-on-one play.
- The western gained ten windows from one. Neither version captured the five reference actions. The candidate changed the identity of the person on the floor. Require manual review before publishing.
