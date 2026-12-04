| Modo | P | Ciclos | Amostras | Tempo Medio/Img (s) | DP/Img (s) | Mediana/Img (s) | Tempo Medio/Ciclo (s) | DP/Ciclo (s) | Speedup Medio | Speedup Global (T_seq/T_p) | Eficiencia Media (%) | Eficiencia Global (%) | MFLOPS Medio | Energia Media (J) | MFLOPS/W Medio |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Sequencial | 1 | 90 | 10170 | 0.1582 | 0.4614 | 0.0354 | 17.8764 | 0.4152 | 1.0000 | 1.0000 | 100.0000 | 100.0000 | 2416.1595 | N/A | N/A |
| OpenMP | 2 | 90 | 10170 | 0.0938 | 0.2658 | 0.0236 | 10.5939 | 0.2297 | 1.6587 | 1.6874 | 82.9358 | 84.3717 | 3981.3083 | N/A | N/A |
| Pthreads | 2 | 90 | 10170 | 0.1316 | 0.3696 | 0.0323 | 14.8702 | 0.2180 | 1.1110 | 1.2022 | 55.5503 | 60.1081 | 2660.8156 | N/A | N/A |
| MPI | 2 | 90 | 10170 | 0.1603 | 0.5067 | 0.0328 | 18.1141 | 0.3285 | 1.1165 | 0.9869 | 55.8250 | 49.3441 | 2682.2897 | N/A | N/A |
