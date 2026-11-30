# MiniMax-H3 на Ascend NPU: результаты экспериментов и перспективы

**Период:** 26–30 ноября 2026 г. · **Статус:** завершена Phase 7, Phase 8 подготовлена к аппаратной валидации (benchmark launcher исправлен).

**Цель:** генерация готового 15-секундного видео со звуком за ≤15 с на 8×Ascend A5. Основная метрика — client end-to-end (E2E), а не сумма серверных вычислений или время первого чанка. Основная платформа разработки — A3.

## 1. Резюме: что уже даёт прирост

| Результат | Исходное время | Полученное время | Эффект |
|---|---:|---:|---:|
| A3, 16 NPU: итоговый W3, overlap 0.15 | 43,79 с | **27,36 с** | **1,60×; −37,5% latency** |
| A3, 16 NPU: самый быстрый W3, overlap 0.05 | 43,79 с | **25,84 с** | 1,69×; −41,0% |
| Phase 6 → Phase 7: улучшение оконного стека | 32,29 с | 27,36 с | −15,3% |
| A3, 8 NPU: первые 3 RGB chunks | 78,79 с | 68,25 с | 1,15×; −13,4% |
| A3, 16 NPU: AdaLN online (Phase 5.1) | 43,81 с | 42,30 с | −3,4%; также экономия HBM |
| A5: исторический sparse quant attention | 38,00 с | 28,33 с | 1,34×; качество недостаточно |

Главный результат — **temporal windowing на каждом шаге denoising**, а не последовательная генерация RGB-чанков. Стабильный кандидат Phase 7: медиана 27,36 с, среднее 27,39 с, максимум 27,55 с (10 запросов). Самый быстрый результат 25,84 с — медиана трёх запросов; качество и стабильность не подтверждены в той же степени. Для ov0.15 также ещё требуется оценка качества.

Рабочая нагрузка Phase 7: FlashGen4 + LightVAE12, offline-merged checkpoint, 1344×768, 362 кадра при 24 FPS (15,083 с), полный звук, четыре шага, rungs 1000/700/400/150, shifts video/audio 12/3, seed 1101, 16×A3 TP2/SP8, Ulysses8/Ring1, Laser с padding heads. Скорости разных исторических кампаний не складываются: checkpoint, топология, pipeline и состав метрик могли различаться.

**Зафиксированные версии:** [Phase 6 / 04e3fbec96](https://github.com/OrangeRedeng/sglang/commit/04e3fbec96f51a838f150e02e938ed2000635580), [Phase 7 runtime / 1900c266e](https://github.com/OrangeRedeng/sglang/commit/1900c266e1cc44318d7548498ef9413f9d339d6d), [Phase 7 final / f67ecf766](https://github.com/OrangeRedeng/sglang/commit/f67ecf766b7a6daf79e5a88e9ad2fe67cd99bb1c). [Phase 6 integration](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-final-integration) · [Phase 7 runtime](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-runtime) · [Phase 7 final fixes](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-final-fixes).

Ссылки на ветки ниже проверены по списку веток GitHub; это навигация к реализации, а не независимая проверка серверных замеров. Исторические результаты привязаны к тематическим веткам, где точный commit запуска неизвестен.

## 2. Оптимизации с измеренным эффектом

### 2.1. Первые запуски chunked generation

**Код и исследовательские ветки:** [Исходная realtime research](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-ascend-realtime-research), [R01 merged baseline](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r01-merged-baseline), [P06 continuation](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p06-continuation), [H05 native windowing](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h05-native-windowing).

Изначальная гипотеза: разделить длинное видео на сегменты, чтобы уменьшить квадратичную стоимость attention. Первые эксперименты использовали native continuation: T2VA для первого чанка и FL2VA для следующих, с RGB boundary conditioning. Каждый чанк проходит все шаги denoising и декодируется отдельно.

| Ранняя конфигурация | Client E2E, с | Server, с | Peak HBM, MB | RTF |
|---|---:|---:|---:|---:|
| 8×A3 B0, native | 77,88 / **78,79** / 82,23 | — | — | — |
| 8×A3, 3 chunks | 68,25 | 50,87 | 44 772 | 4,52 |
| 16×A3, L16 Turbo, 8 steps | 85,30 / 89,28 / 83,53 | 83,48 | 55 140 | — |
| Turbo FA B0, 8 steps (исторический контроль) | 123,89 | — | — | — |
| 16×A3, merged FlashGen4, native | ≈43,90* | 43,77 | 52 228 | — |
| 16×A3, FlashGen4, 3 chunks | 45,60 | 29,62 | 43 366 | 3,02 |
| 16×A3, FlashGen4, 6 chunks | 65,53 | 41,54 | 42 040 | 4,34 |

*43,90 с — восстановленный client baseline R01/ранней кампании; не гарантированно тот же запрос, что серверные 43,77 с. RTF = client E2E / продолжительность результата. Server для chunks — сумма серверного времени чанков. HBM приведён в исходных единицах MB, не GiB. Для Turbo FA топология отдельно не восстановлена. Сравнение Turbo8 и FlashGen4 не является чистой абляцией количества шагов: различаются checkpoints и конфигурации.

На 8 NPU три чанка сократили client E2E на 10,54 с. На 16 NPU три чанка сократили сумму server time на 14,15 с (−32,3%), peak HBM на 17,0%, но E2E составил 45,60 с, то есть не превзошёл ранний native client baseline около 43,90 с. Разность между E2E и server time составила 15,98 с; для шести чанков — 23,99 с. Это суммарные издержки вне учтённого server time, а не измерение одного конкретного оператора.

**Вывод:** chunking полезен для ограничения длины attention и памяти, но многократное декодирование, обработка boundary frames, запросы и сборка файла ограничивают ускорение. Шесть чанков оказались слишком дорогими. Это мотивировало step-major windowing и latent continuation без промежуточных AV decode/encode.

### 2.2. Windowing: от первых прототипов до Phase 7

**Код и исследовательские ветки:** [Global-local windowing](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-global-local-windowing), [R03 seam windowing](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r03-seam-windowing), [H05 native windowing](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h05-native-windowing), [Phase 7 final fixes](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-final-fixes).

В step-major windowing все окна извлекаются из одного глобального AV latent state на одном уровне шума. Предсказания объединяются в overlap, после чего scheduler один раз обновляет глобальное состояние. W3/LLLL: 12 DiT forwards, но только четыре глобальных обновления и один финальный AV decode. Абсолютные RoPE positions сохраняются. Shifted seams смещают границы между шагами, чтобы ослабить пограничные артефакты.

| Кампания / политика | Client E2E, с | Комментарий |
|---|---:|---|
| Phase 3 B0 | 43,71 | Контроль |
| Phase 3 LLLL fixed | 34,44 | Первое существенное ускорение, −21,2% |
| Phase 3 LLLL shifted | 36,06 | Более медленно, чем fixed в этой серии |
| Phase 3 GLLL shifted | 36,73 | Один глобальный шаг |
| Phase 3 context / adaptive / fixed (другая серия) | 37,37 / 37,67 / 38,08 | Не превзошли LLLL fixed |
| Phase 5.1 B0 | 43,81 | Контроль новой серии |
| Phase 5.1 GLLL / LLLL shifted | 37,12 / 34,59 | −15,3% / −21,0% |
| Phase 6 C1-FINAL | 32,29 | 5 запусков; mean 32,30; max 32,46 |

**Phase 7, финальная серия (16×A3):**

| Политика | Overlap | Медиана E2E, с | N |
|---|---:|---:|---:|
| Native B0 | — | 43,79 | 3 |
| W2 shifted | 0.08 | 32,42 | 3 |
| W2 shifted | 0.05 | 30,90 | 3 |
| W3 GLLL shifted | 0.08 | 30,18 | 3 |
| W3 LLLL fixed | 0.08 | 26,45 | 3 |
| W3 LLLL shifted | 0.05 | **25,84** | 3 |
| W3 LLLL shifted | 0.08 | 26,55 | 5 |
| W3 LLLL shifted | 0.15 | **27,36** | 10 |
| W3 LLLL shifted | 0.20 | 28,32 | 3 |
| W3 LLLL shifted | 0.25 | 29,39 | 3 |

G — полный глобальный forward; L — локальные оконные forwards. W2/W3 — число окон; overlap в W3 определяется относительно номинальной длины окна. В Phase 7 W3 предпочтительнее W2 по latency. Увеличение overlap 0.08→0.15 стоит около 0,81 с. Кандидат ov0.15 выбран для проверки качества, а не потому, что оно уже доказано. У W2 ov0.05 сообщались артефакты швов; переносить это наблюдение на все W3 нельзя. Глобальный первый шаг дороже, но может помогать глобальной согласованности.

### 2.3. AdaLN и улучшения DiT/output pipeline

**Код и исследовательские ветки:** [P05 AdaLN](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p05-adaln), [R04 dispatch/memory](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r04-dispatch-memory), [P01 runtime](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p01-r04-runtime), [R05 operator/overlap port](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r05-53105-port-overlap), [P03 output overlap](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p03-output-overlap), [P04 residency](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p04-residency), [P10 integration](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p10-integration).

| Эксперимент | Контроль → результат | Эффект / ограничение |
|---|---|---|
| AdaLN online, Phase 5.1 | 43,81 → 42,30 с; HBM 52 014 MB | −3,4%; сообщалась byte-exact parity относительно branch reference; −17,1% HBM |
| AdaLN online, другая серия Phase 6 | HBM 52,5 → 42,4 GB | −10,1 GB; latency отдельного online режима 44,30 с (3 запуска) |
| A1, Phase 6 (без оконной аппроксимации) | 44,06 → 42,21 с | −4,2%; mean 42,48; max 43,21 |
| C1-FINAL, Phase 6 | 44,06 → 32,29 с | −26,7%; LLLL shifted + инженерные оптимизации |

В A1 сочетались AdaLN online и компактный output pipeline. В восстановленных обсуждениях экономия output оценивается в 1,5–2 с, однако отдельного полного matched ablation для неё нет. Эффект online AdaLN по latency различается между сериями; более устойчивый результат — сокращение памяти.

В общий стек вошли: оптимизация RoPE и RMSNorm/AddRMSNorm, QKV packing, fused modulation, Direct Laser postprocessing, Ulysses head pipeline groups=2, window workspace reuse, оптимизация передачи кадров с NPU, устранение лишних синхронизаций при создании constants и между DiT/decode, удаление лишней нормализации в fallback. Индивидуальные ускорения этих изменений не выделены; их нельзя складывать с измеренным эффектом C1.

FlashGen4 и LightVAE12 входят в актуальный baseline. Переход с более тяжёлых моделей/декодеров и offline-merge полезны, но чистых сопоставимых чисел по каждому изменению в извлечённых материалах нет. Не следует повторно прибавлять их эффект к ускорению Phase 7.

### 2.4. Топология и scaling

**Код и исследовательские ветки:** [H06 topology screen](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h06-topology-screen), [H03 HCCL diagnostics](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h03-hccl-diagnostics), [R07 distributed AV workers](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r07-dist-av-workers).

В отдельной Phase 5 серии BASE-8 = 70,76 с E2E / 65,40 с server / 63 220 MB HBM; BASE-16 = 49,60 с E2E / 44,26 с server / 62 753 MB. Это 1,43× E2E при удвоении устройств; не путать с более поздним FINAL-16 43,81 с.

| Laser topology | E2E, с | Peak HBM, MB | Итог |
|---|---:|---:|---|
| 16 NPU TP2/SP8 | 44,00 | 62 655 | Самая быстрая из измеренных топологий |
| 16 NPU TP4/SP4 | 49,07 | 46 347 | Меньше память, медленнее |
| 16 NPU TP8/SP2 | 47,16 | 38 783 | −38,1% HBM, +7,2% latency к TP2/SP8 |
| 8 NPU TP8/SP1 | 81,12 | 46 034 | Медленнее |
| TP1/SP8 | — | — | ERR99999 |

Head padding позволил использовать Laser/SP8 при несовместимости числа TP-local heads с SP degree. Для A3 выбран TP2/SP8; для Phase 8 A5 — TP2/SP4 (8 NPU). Уменьшение HBM не равно ускорению; альтернативные топологии могут пригодиться при недостатке памяти.

### 2.5. Квантизация и sparse attention

**Код и исследовательские ветки:** [R02 selective quantization](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r02-selective-quant), [H08 quality/attention](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h08-quality-attention), [P09 MindIE](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p09-mindie), [R08 attention/cache](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r08-attention-cache-recovery).

| Эксперимент | Контроль | Результат | Вывод |
|---|---:|---:|---|
| Исторический A5 sparse quant | 38,00 с | 28,33 с | −25,4% latency, низкое качество |
| MindIE-SD reference, SP8, CANN 9.1, 4-step LoRA + MXFP8 weights / sparse MIX | 62,55 с (dense BF16) | 28,45 с | 2,20× для внешней конфигурации, качество не проверено |
| Историческая selective W8A8 серия (#44738, по обсуждению) | 55,19 с BF16 | 51,01 с full / 49,91 с selective | Selective лучше, но не matched с Phase 7 |
| Phase 3 Q2B | 115,33 с | 113,75 с | −1,4% latency; −6,94% HBM |
| Phase 5.1 Q2 Laser | 43,81 с | 42,95 с | −2,0%; HBM 58 184 MB; quality pending |

MindIE-SD MIX (INT8 Q/K + FP8 V) не является MXFP4 sparse attention. A5 RFv3 MXFP4 Q/K/V и MXFP8 веса DiT — независимые механизмы. Текущий four-step MXFP4 provider и политика ещё требуют аппаратной валидации. Поздняя INT8 серия оказалась нейтральной (см. раздел 5).

## 3. Подготовленные, но ещё не измеренные реализации (Phase 8)

| Ветка / commit | Что реализовано | Что предстоит проверить |
|---|---|---|
| [A3 INT8 NZ](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-a3-nz) · [6d19984e45](https://github.com/OrangeRedeng/sglang/commit/6d19984e45d140b99e10a90296b0bd0ca7556389) | Load-time FRACTAL_NZ, ND/NZ receipts, matched FC2/fused cases | Реальный формат и kernel dispatch, ускорение |
| [RGB chunking](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-rgb-chunking) · [168430eff6](https://github.com/OrangeRedeng/sglang/commit/168430eff6a5ea621119f99e276cc6d0385aca71) | Кумулятивное округление PCM, direct stitching без промежуточных FFV1/MKV | AV coverage, seams, E2E; исходный Phase 7 failure не локализован |
| [Latent continuation](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-latent-continuation) · [e5805f90f6](https://github.com/OrangeRedeng/sglang/commit/e5805f90f60bdc8acb6bd1a996f9de47fb0a7709) | AV latent guides, абсолютная временная шкала, overlap discard, единый decode; 3 чанка × 4 шага | Ref2VA-подобные guides на T2VA/FL2VA checkpoint, качество, HBM |
| [A5](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-a5) · [a74b82ca45](https://github.com/OrangeRedeng/sglang/commit/a74b82ca45cdea7bdc16053b4be0f45562436785) | RFv3 MXFP4 sparse внутри W3, RGB chunking, MXFP8 weight options, dispatch receipts | Установленный provider, четырёхшаговая политика, реальные MXFP4 operands |
| [GLM-style WP2](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-wp) · [696b7287fa](https://github.com/OrangeRedeng/sglang/commit/696b7287fa2dd1cd00e946219d694debded1d2c0) | Две resident TP2/SP4 группы через CFG axis, same-step prediction exchange, один global update | HBM, HCCL, фактическая concurrency, корректность |
| [Benchmark prep](https://github.com/OrangeRedeng/sglang/tree/research/h3-p8-benchmark-prep) · [9e7a889a60](https://github.com/OrangeRedeng/sglang/commit/9e7a889a604166373f3300d6577abbc90ca5b5f5) → [2fcbc36a83](https://github.com/OrangeRedeng/sglang/commit/2fcbc36a834da9df4c8b32c7d2c97ede87a8f351) | 24 основные + 3 условные W3 INT8 конфигурации, source pins, изоляция окружения, SLLL/LLLS | Восстановить device-only patches Phase 7; подтвердить provider и policy на A5 |

WP2: при W2 группы могут исполнить два окна одновременно (4 параллельных раунда за запрос); при W3 — два раунда на шаг, 8 раундов всего, статическое распределение 2/1. Веса реплицируются, поэтому ускорение и HBM fit не гарантированы. Ветка поддерживает A3 dense BF16, но ещё не A5/sparse; true tensor batching, WP4 и четыре окна не реализованы.

До запуска восстановить device-only commits `29ec1b6827`, `363329d3a9` с серверной копии; не объединять независимые ветки. В коммите [2fcbc36a83](https://github.com/OrangeRedeng/sglang/commit/2fcbc36a834da9df4c8b32c7d2c97ede87a8f351) подтверждены исправления benchmark-prep: `num_steps` проверяется и удаляется перед передачей policy, window workspace включён для оконных запусков, runtime A3/A5 разделён, добавлены три условных W3 INT8 cases (только после подтверждения native NZ benefit). Аппаратные результаты отсутствуют.

## 4. Перспективы и исследовательская программа

**Код и исследовательские ветки:** [R07 distributed AV workers](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r07-dist-av-workers), [R08 attention/cache recovery](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r08-attention-cache-recovery), [P07 temporal audit](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p07-temporal-audit), [P06 continuation](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p06-continuation).

| Приоритет | Направление | Содержание |
|---|---|---|
| P0 | A5 native sparse, RGB chunking и W3 sparse | Сравнить при одинаковом MXFP8 weight profile, checkpoint и 8 NPU; проверить качество |
| P0 | WP2 на A3 | W2/W3 vs WP1 на тех же 16 NPU; измерить communication и critical path |
| P1 | Гибридные расписания SLLL / LLLS | Глобальный sparse step в начале/конце + локальные dense steps; 10 DiT forwards для W3; доступны через G/L и skip counts |
| P1 | Latent continuation | Снять overhead промежуточных VAE и MP4, затем при успехе перенести на A5 |
| P1 | Native AV SWA / static BSA | Четыре глобальных DiT forwards, статическая temporal block mask, global text/audio; потенциально дешевле dynamic routing |
| P2 | Static local + dynamic global sparse | Гарантированные локальные связи + выборочные дальние блоки, повторное использование routing indices |
| P2 | Adaptive DiT cache / AV disagreement | Решения о вычислениях на следующем шаге по расхождению AV predictions; защитить overlap и cross-modal связи |
| P2 | Temporal compression + RIFE (P07) | Меньше video latent tokens при полном аудио timeline; проверка движения и lip sync |
| P3 | Layer-wise hybrid, FFN/token freezing, FastH3 | Выбор sparse/local/global по слоям; исследовать Few-step sensitivity, FastH3 Dense/V2/Turbo и VDN-H3 |

**Почему SWA отличается от текущего W3.** W3 ограничивает весь DiT, повторяя часть FFN/QKV/AdaLN и merging predictions. Native SWA/STA ограничивает только attention в слоях, оставляя глобальный hidden state и 4 DiT forwards. При равной sparsity статические блоки могут быть дешевле RainFusion за счёт исключения динамического индексатора, но могут терять важные дальние связи. Для H3 нужна modality-aware mask, а не обычная диагональная маска всей packed sequence. На A5 стоит проверить возможность подачи собственных block indices в BSA до разработки нового kernel.

**Гипотезы научной новизны:** AV-aware disagreement для adaptive overlap/attention; critical-path-aware распределение вычислительного бюджета WP-групп; static local + dynamic global BSA с защитой AV-conditioning; boundary-aware caching. Это гипотезы, а не установленные новые методы. Необходимо сравнение с аналогами: [STA](https://arxiv.org/abs/2502.04507), [DualParal](https://arxiv.org/abs/2505.21070), [FlowLong](https://arxiv.org/abs/2605.20910), [Video DeltaNet](https://arxiv.org/abs/2609.20744), [Sol³](https://arxiv.org/abs/2611.32562), [Spark-H3](https://arxiv.org/abs/2611.24256), [DecoupAttn](https://arxiv.org/abs/2611.05917), FreezePlan и Cache-DiT. Ссылки восстановлены из исследовательского обсуждения, библиография здесь заново не верифицировалась.

**Ограничения бюджета:** сначала один measured request после необходимого warmup; дополнительные повторения и multi-seed quality только для лучших кандидатов. Код и benchmark выполняются разными агентами. Не заявлять достижение real-time по server time. Историческая расчётная оценка интегрированной A5 конфигурации около 14,7 с не является замером.

## 5. Эксперименты без прироста, регрессии и незавершённые проверки

### 5.1. Runtime и INT8: Phase 7

**Код и исследовательские ветки:** [Phase 7 runtime](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-runtime), [Phase 7 final fixes](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-phase7-final-fixes), [R02 selective quantization](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r02-selective-quant).

| Изменение | Контроль, с | Результат, с | Итог |
|---|---:|---:|---|
| Native FC2 W8A8 | 43,72 | 43,74 | Нейтрально |
| Fused npu_dequant_swiglu_quant + FC2 W8A8 | 43,72 | 43,73 | Dispatch подтверждён, E2E без прироста |
| BF16 allow_internal_format | 26,55 | 26,63 | Нейтрально |
| TASK_QUEUE_ENABLE=1 / 2 | 26,55 | 26,59 / 26,53 | Нейтрально |
| OMP_NUM_THREADS=1 / 4 | 26,55 | 26,55 / 26,57 | Нейтрально |
| Allocator expandable segments | 26,55 | 26,53 | Нейтрально |
| NUMA auto binding | 26,55 | 26,58 | Нейтрально |

INT8 fc2 имел ND, а не FRACTAL_NZ, несмотря на подходящие K=5376 и N=7168. Поэтому нейтральный результат не опровергает потенциал NZ; исправление подготовлено в Phase 8. HCCL AIV не проверялся, TASK_QUEUE_ENABLE=0 не имеет восстановленного численного результата. Host: 640 CPU, 8 NUMA nodes, performance governor, balancing off; дополнительные runtime sweeps не приоритетны.

### 5.2. VAE, graph, overlap, AdaLN memo

**Код и исследовательские ветки:** [R06 VAE/graph/pipeline](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r06-vae-graph-pipeline), [P02 VAE correctness](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p02-vae-correctness), [H04 VAE diagnostics](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h04-vae-diagnostics), [P03 output overlap](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p03-output-overlap), [P05 AdaLN](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p05-adaln).

| Эксперимент | Результаты, с | Вывод |
|---|---|---|
| Phase 3 graph | 43,71 → 48,95 | Регрессия; parity fail |
| Phase 3 AV pipeline overlap | 43,71 → 43,22 | Реальный overlap не активировался; эффект не доказан |
| Phase 3 workspace отдельно | 34,44 → 34,43 | Без значимого прироста отдельно |
| AdaLN memo OFF → ON | 47,44 → 50,61 | Замедление; не путать с успешным online AdaLN |
| TileParallel B1, ранняя серия TP1/2/4/8 | 44,33 / 44,15 / 44,19 / 44,03 | Практически одинаково; TP8-B8 init OOM |
| TileParallel B1, исправленная серия Phase 5.1 TP1/2/4/8 | 58,95 / 51,64 / 47,08 / 45,11 | 1,31× внутри ветки, но медленнее 43,81 с baseline |
| TileParallel TP8B8, Phase 5.1 | 46,35 | Медленнее TP8B1; отдельная серия, не ранний OOM |
| Rectangular VAE tiles | Числа не восстановлены | Регрессия |
| Tile batch tuning | B2 отмечен как оптимальный в Phase 5 | Точные matched цифры не восстановлены |

Owner gather/HCCL, pipeline AV overlap/prefetch, offline AdaLN sidecar и ряд графовых улучшений были заблокированы либо не подтвердили фактическое ускорение. Не запускать заново без новой гипотезы или профиля.

### 5.3. Алгоритмические ограничения и недействительные сравнения

**Код и исследовательские ветки:** [H02 port](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h02-port-53105), [H07 cache diagnostics](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h07-cache-diagnostics), [P07 temporal audit](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p07-temporal-audit).

- Шесть RGB chunks: 65,53 с E2E; меньше HBM, но хуже latency. Три чанка на 16 A3 также не превзошли native по полному E2E до ремонта. Anchor-parallel имеет ограничения по предоставлению anchors; результат сопоставимого измерения не восстановлен.
- Global dense step: GLLL W3 30,18 с против LLLL 26,55 с при ov0.08. Возможная польза для качества остаётся гипотезой. Adaptive/context seams не превзошли простой fixed/shifted baseline в Phase 3.
- Full W8A8: ранние сообщения о деградации качества; selective подход предпочтительнее. Точный набор метрик качества не восстановлен.
- H02 combined: результат признан недействительным из-за двойного применения LoRA. Runtime LoRA запрещён в последующих контролях; checkpoint lineage и offline merge обязательны.
- Temporal/spatial compression, FFN active fractions 1.0/0.75/0.50, FastH3 Dense/V2, Cache-DiT/region freezing, GLM-style batching и расширенная AV continuation: нет подтверждённых сопоставимых результатов в доступных фрагментах; не считать ни неудачей, ни ускорением. P08 spatial compression был отложен; P09 ограничен MindIE-SD.

### 5.4. Slow-mode и дисциплина измерений

**Код и исследовательские ветки:** [R09 campaign supervision](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-r09-campaign-supervision), [P01 R01 contracts](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-p01-r01-contracts), [H09 experiment controller](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h09-experiment-controller), [H03 HCCL diagnostics](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-h03-hccl-diagnostics).

Ранее отдельные запросы замедлялись на 6–10 с. В F-D1 встречались шаги около 8,7 с против 5,4 с у быстрых запросов. Диагностика указывала на рост host enqueue (около +6,4 с против +0,3 с HCCL в одном анализе), но первопричина не доказана. В Phase 7 финальные 5 и stability 10 запросов прошли без slow-mode (максимум 27,55 с). Это не означает, что причина устранена.

В Phase 2.2 исправления контроля измерений были распространены на R02–R09 из R01 (`1982bffa`): offline-merge provenance, запрет runtime LoRA, реальные execution counters, precision evidence, исключение profiled/diagnostic samples из latency. В раннем R01 сообщалась exact decoded-video/PCM parity. Для приблизительных алгоритмов windowing/sparse требуется отдельная quality validation; execution counts и флаг `exact` сами по себе качество не подтверждают.

## 6. Заключение и полнота данных

На 16×A3 стабильное ускорение текущей конфигурации составляет 1,60× (43,79 → 27,36 с). Наиболее сильный вклад — temporal windowing; AdaLN и runtime-оптимизации помогают latency и HBM. Следующий аппаратный этап должен определить, насколько эффективны MXFP4 sparse, latent continuation и WP2, прежде чем объединять лучшие реализации. Цель ≤15 с на 8×A5 остаётся открытой.

**Источники:** предоставленный Phase 7 report, текущий чат, доступные восстановленные фрагменты проектных чатов «Архив снова» и «Исследуй ускорение генерации», статический аудит опубликованных Phase 8 commits. Дополнительные исходные точки: [NPU support](https://github.com/OrangeRedeng/sglang/tree/minimax-h3-on-npu-support) и [Realtime research](https://github.com/OrangeRedeng/sglang/tree/feat/minimax-h3-ascend-realtime-research). В сравнении с первой версией восстановлены ранние 8/16-NPU chunking и Turbo серии, BASE-8/16, полный доступный перебор Laser topology, Phase 3 seam policies, Q2B, две разные TileParallel серии, AdaLN memo/online и детали slow-mode. Полные серверные ledger/MP4/профили и исходные сообщения всех кампаний недоступны; исчерпывающую нумерацию R01–R09 и P01–P10 подтвердить не удалось (часть исторических обозначений в сводках противоречит друг другу). Неизвестные числа не заменены оценками. Никаких новых аппаратных измерений в рамках подготовки отчёта не проводилось.
