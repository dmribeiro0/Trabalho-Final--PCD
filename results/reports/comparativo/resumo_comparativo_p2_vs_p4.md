# Comparativo de Escalabilidade (P=2 vs P=4) — Pipeline 5 Filtros

## 1. Resumo Comparativo (Sequencial P=1 vs Modos Paralelos)

| Modo | P | Tempo Medio/Ciclo (s) | DP/Ciclo (s) | Speedup Global | Eficiencia Global (%) | MFLOPS Medio |
| --- | --- | --- | --- | --- | --- | --- |
| Sequencial | 1 | 17.8323 | 0.3599 | 1.0000 | 100.0000 | 2414.0436 |
| OpenMP | 2 | 10.5939 | 0.2297 | 1.6874 | 84.3717 | 3981.3083 |
| Pthreads | 2 | 14.8702 | 0.2180 | 1.2022 | 60.1081 | 2660.8156 |
| MPI | 2 | 18.1141 | 0.3285 | 0.9869 | 49.3441 | 2682.2897 |
| OpenMP | 4 | 7.7212 | 0.0869 | 2.3038 | 57.5958 | 4585.8889 |
| Pthreads | 4 | 9.5295 | 0.1233 | 1.8666 | 46.6662 | 3992.9793 |
| MPI | 4 | 13.0690 | 0.1641 | 1.3611 | 34.0275 | 3629.3102 |

## 2. Escalabilidade por Faixa de Resolução

| Faixa de Resolucao | Modo | P | Tempo Medio (s) | Speedup Global | Eficiencia Global (%) | MFLOPS Medio |
| --- | --- | --- | --- | --- | --- | --- |
| Pequena (<0.3 MP) | OpenMP | 2 | 0.0165 | 1.5907 | 79.5353 | 4052.8256 |
| Pequena (<0.3 MP) | OpenMP | 4 | 0.0153 | 1.7172 | 42.9304 | 4366.5978 |
| Pequena (<0.3 MP) | Pthreads | 2 | 0.0248 | 1.0563 | 52.8130 | 2592.9522 |
| Pequena (<0.3 MP) | Pthreads | 4 | 0.0167 | 1.5772 | 39.4309 | 3833.3552 |
| Pequena (<0.3 MP) | MPI | 2 | 0.0234 | 1.1198 | 55.9898 | 2802.4879 |
| Pequena (<0.3 MP) | MPI | 4 | 0.0175 | 1.5045 | 37.6120 | 3736.4355 |
| Média (0.3-1.0 MP) | OpenMP | 2 | 0.0340 | 1.6201 | 81.0065 | 3934.5930 |
| Média (0.3-1.0 MP) | OpenMP | 4 | 0.0291 | 1.9037 | 47.5929 | 4535.0684 |
| Média (0.3-1.0 MP) | Pthreads | 2 | 0.0487 | 1.1331 | 56.6534 | 2697.8431 |
| Média (0.3-1.0 MP) | Pthreads | 4 | 0.0326 | 1.7011 | 42.5285 | 4010.7536 |
| Média (0.3-1.0 MP) | MPI | 2 | 0.0519 | 1.0620 | 53.0976 | 2609.6038 |
| Média (0.3-1.0 MP) | MPI | 4 | 0.0371 | 1.4927 | 37.3171 | 3590.6064 |
| Grande (1.0-3.0 MP) | OpenMP | 2 | 0.0977 | 1.6480 | 82.3977 | 3958.0232 |
| Grande (1.0-3.0 MP) | OpenMP | 4 | 0.0764 | 2.0908 | 52.2705 | 5007.5275 |
| Grande (1.0-3.0 MP) | Pthreads | 2 | 0.1368 | 1.1764 | 58.8194 | 2806.7167 |
| Grande (1.0-3.0 MP) | Pthreads | 4 | 0.0880 | 1.8151 | 45.3780 | 4347.9669 |
| Grande (1.0-3.0 MP) | MPI | 2 | 0.1475 | 1.0908 | 54.5401 | 2633.9160 |
| Grande (1.0-3.0 MP) | MPI | 4 | 0.1064 | 1.5019 | 37.5465 | 3627.2680 |
| Muito Grande (>3.0 MP) | OpenMP | 2 | 0.9525 | 1.7227 | 86.1367 | 3638.7803 |
| Muito Grande (>3.0 MP) | OpenMP | 4 | 0.6347 | 2.5687 | 64.2174 | 5333.9793 |
| Muito Grande (>3.0 MP) | Pthreads | 2 | 1.3203 | 1.2427 | 62.1371 | 2642.5889 |
| Muito Grande (>3.0 MP) | Pthreads | 4 | 0.8336 | 1.9558 | 48.8958 | 4182.0584 |
| Muito Grande (>3.0 MP) | MPI | 2 | 1.7506 | 0.9373 | 46.8639 | 2111.8433 |
| Muito Grande (>3.0 MP) | MPI | 4 | 1.2600 | 1.2940 | 32.3508 | 2897.1124 |
