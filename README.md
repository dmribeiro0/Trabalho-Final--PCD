# Filtros convolucionais paralelos — projeto experimental

Este projeto compara a aplicação de filtros convolucionais em imagens usando execução sequencial, OpenMP, Pthreads, MPI e CUDA. A pesquisa pretende investigar como a divisão dos dados afeta o desempenho e a eficiência energética. A hipótese é que blocos com boa localidade de memória tenham melhor desempenho que divisões cíclicas ou blocos muito pequenos.

## Estado atual

O programa aplica cinco filtros: laplaciano (`laplacian`), Sobel horizontal (`sobel_h`), Sobel vertical (`sobel_v`), nitidez (`sharpen`) e desfoque (`blur`). Ele mede o tempo de uma execução (agora com `gettimeofday`), estima operações por segundo (FLOPS/MFLOPS), calcula a aceleração (speedup) e a eficiência em relação a uma execução sequencial do mesmo filtro, e — quando disponível — mede a energia consumida via Intel RAPL para derivar MFLOPS/Watt.

Para experimentos repetidos existe um sistema de *cycle test*: executar um algoritmo N vezes sobre uma imagem e um kernel escolhidos, recolhendo as métricas de cada execução e gravando as N linhas num ficheiro CSV.

A divisão por blocos e as estratégias de distribuição ainda não estão implementadas. A opção `-b` é aceita e registrada nas métricas, mas não altera o processamento. O código dos filtros usa matrizes fixas de 3 × 3; use `-s 3`. O arquivo `config/defaults.yaml` registra parâmetros planejados, mas não é lido pelo programa.

## Métricas

O módulo de métricas (`src/core/metrics.c`) calcula:

- **FLOPS / MFLOPS** — número de operações de ponto flutuante por segundo. A contagem usa o frame completo: `total_flops = 2 × largura × altura × canais × k × k` (cada pixel de saída faz `k×k` multiplicações e `k×k` somas por canal; canais = 3, `k` = tamanho do kernel).
- **Speedup(P) = T_s / T_p(P)** — `T_s` é o tempo sequencial de baseline (média de um ciclo sequencial sobre a mesma imagem+kernel) e `T_p` o tempo da versão paralela.
- **Eficiência = Speedup(P) / P** — `P` é o número de threads usadas pela execução paralela, configurável via `-p` (runner) / `--threads` (executável único) / `THREADS=` (Makefile), com padrão 4. Para o modo sequencial `P = 1`. Não é definida para CUDA (onde `P` não corresponde a threads de CPU) e é registrada como `N/A`.
- **MFLOPS/Watt** — eficiência energética. A energia é medida via Intel RAPL (`/sys/class/powercap/intel-rapl:*/energy_uj`), lida imediatamente antes e depois da região cronometrada; `potência média = energia / tempo` e `MFLOPS/Watt = MFLOPS / potência`.

### Requisitos do RAPL

A leitura de energia requer uma CPU Intel com o subsistema *powercap* exposto em `/sys/class/powercap/intel-rapl`. Os contadores `energy_uj` costumam exigir privilégios de leitura (root ou capacidade adequada); em contentores ou máquinas sem RAPL a medição degrada graciosamente e os campos de energia são gravados como `N/A` (ou `null` no JSON). O módulo trata o *wraparound* do contador usando `max_energy_range_uj`.

## Cycle tests

Um *cycle test* executa um algoritmo N vezes e grava uma linha de métricas por execução num CSV.

```sh
make runner                       # Compila o runner de CPU (seq/omp/pthread)
make cuda-runner                  # Compila o runner CUDA (requer nvcc + GPU)

# Um ciclo (MODE, KERNEL, IMAGE, N, THREADS) -> CSV
make cycle-test MODE=omp KERNEL=sharpen IMAGE=images/a.jpg N=30 THREADS=8

# Um ciclo para cada combinação de modos de CPU x kernels
make cycle-all N=30 THREADS=8
make cycle-all CYCLE_MODES='seq omp pthread cuda' N=30   # inclui CUDA
```

Também é possível chamar o runner diretamente:

```sh
./bin/runner/runner -m pthread -i images/a.jpg -k blur -n 30 -p 8 -c results/csv/pthread_blur.csv
./bin/runner/runner_cuda -m cuda -i images/a.jpg -k blur -n 30   # variante CUDA
```

Opções do runner: `-m` modo, `-i` imagem, `-k` kernel, `-n` repetições, `-c` caminho do CSV (padrão `results/csv/<modo>_<kernel>.csv`), `-s` tamanho do kernel, `-p` número de threads (omp/pthread; padrão 4).

### Formato do CSV

Cada ciclo grava um cabeçalho seguido de N linhas (uma por execução) com as colunas:

```
timestamp,mode,image,image_w,image_h,kernel,kernel_size,run_index,threads_p,
time_s,flops,mflops,energy_joules,avg_power_w,mflops_per_watt,speedup,efficiency
```

Campos indisponíveis (ex.: energia sem RAPL, eficiência de CUDA) são gravados como `NA`. Se o ficheiro já existir, novas linhas são acrescentadas sem repetir o cabeçalho.

## Benchmark completo em container (90 ciclos — P = 2 e P = 4)

O benchmark comparativo completo entre **Sequencial (`seq`)**, **OpenMP (`omp`)**, **Pthreads (`pthread`)** e **MPI (`mpi`)** deve ser executado **dentro do container Docker** (`ambiente_pcd`, configurado com 4 CPUs, 4 GB de RAM, OpenMPI e Python).

### 1. Construir e iniciar o container

```sh
docker compose up -d --build
```

> Para subir a variante com suporte a GPU NVIDIA (opcional), use `docker compose --profile gpu up -d --build`.

### 2. Executar os 90 ciclos para P = 2 e P = 4

```sh
docker compose exec pcd-env bash scripts/run_benchmark.sh
```

O script compila `bin/benchmark/benchmark_mpi` e executa duas baterias seguidas (`P = 2` e `P = 4`), com a seguinte ordem de laços em cada bateria:

```text
para ciclo = 1 .. 90              (novo grupo de processos mpirun + limpeza de page cache)
  para imagem em images/          (todas as imagens da pasta, ordenadas)
    1. seq     (P = 1)            -> 5 filtros encadeados em sequência
    2. omp     (P = 2 ou 4)       -> 5 filtros encadeados em sequência
    3. pthread (P = 2 ou 4)       -> 5 filtros encadeados em sequência
    4. mpi     (P = 2 ou 4)       -> 5 filtros encadeados em sequência
```

**Garantia de limpeza de RAM/cache entre execuções:**
1. Cada ciclo (`1..90`) inicia em um novo grupo de processos do SO (`mpirun`).
2. Antes de cada ciclo, executa `sync` e `echo 3 > /proc/sys/vm/drop_caches` dentro do container privilegiado.
3. Antes de cada modo (`seq`, `omp`, `pthread`, `mpi`), os buffers anteriores são zerados (`memset`), liberados com `free` + `malloc_trim(0)`, o cache da CPU (L1/L2/L3) é limpo com um buffer de varredura (`32 MB`) e a imagem é recarregada do disco fora da região cronometrada. Durante `seq`, `omp` e `pthread`, os ranks MPI trabalhadores dormem em `read()` bloqueante (0% de CPU).

**Opções via variáveis de ambiente** (exemplo para teste rápido de validação):

```sh
# Teste rápido (2 ciclos, 6 imagens, P=2 e P=4)
docker compose exec -e CYCLES=2 -e MAX_IMAGES=6 pcd-env bash scripts/run_benchmark.sh

# Rodar apenas P=4 com 90 ciclos
docker compose exec -e PROCS_LIST="4" pcd-env bash scripts/run_benchmark.sh
```

Variáveis aceitas: `CYCLES` (padrão `90`), `PROCS_LIST` (padrão `"2 4"`), `IMAGES_DIR` (padrão `images`), `KERNEL_SIZE` (padrão `3`), `FLUSH_MB` (padrão `32`), `MAX_IMAGES` (padrão `0` = todas), `RUN_PLOT` (padrão `1`).

### 3. Gerar tabelas e gráficos comparativos em Python

Ao final de `scripts/run_benchmark.sh`, os gráficos e tabelas são gerados automaticamente. Para gerar/atualizar manualmente a partir dos CSVs já coletados:

```sh
docker compose exec pcd-env make plot
```

Ou passando caminhos específicos:

```sh
docker compose exec pcd-env python3 scripts/plot_results.py \
  --csv results/csv/benchmark_90_cycles_p2.csv results/csv/benchmark_90_cycles_p4.csv \
  --plots-dir results/plots \
  --reports-dir results/reports
```

**Arquivos gerados:**
- `results/csv/`: `benchmark_90_cycles_p2.csv` e `benchmark_90_cycles_p4.csv`.
- `results/reports/{p2,p4,comparativo}/`: tabelas em `.csv`, `.md` e `.tex` (LaTeX), além do consolidado `resumo_comparativo.md` e `resumo_comparativo_p2_vs_p4.md`.
- `results/plots/{p2,p4}/`: tempo médio por modo, speedup e eficiência paralela, MFLOPS, boxplot dos 90 ciclos, evolução ao longo dos 90 ciclos, escalabilidade por tamanho da imagem e top 10 maiores imagens (mais energia/MFLOPS por Watt quando RAPL estiver disponível).
- `results/plots/comparativo/`: comparação direta `P = 2` vs `P = 4` (tempo por ciclo, curvas de escalabilidade forte de speedup e eficiência, MFLOPS e speedup por porte de imagem).

### 4. Encerrar o container

```sh
docker compose down
```

## Compilação e testes

São necessários GCC e `make`. Para CUDA, também são necessários `nvcc` e uma GPU NVIDIA disponível.

```sh
make                              # Compila a versão sequencial
make omp                          # Compila a versão OpenMP
make pthread                      # Compila a versão Pthreads
make cuda                         # Compila a versão CUDA
make test-all                     # Executa os quatro modos com os cinco filtros
make test-all MODES='seq omp pthread'  # Executa apenas os modos de CPU
make clean                        # Remove os executáveis de bin/
```

`make test-all` usa `images/a.jpg` e grava cada imagem e seu `metrics.json` em `results/<modo>/<filtro>/`. O comando para no primeiro erro. A versão CUDA exige GPU para executar; sem ela, use a variante de CPU indicada acima. As saídas em `results/` não são removidas por `make clean`.

## Uso

Cada modo tem seu executável em `bin/<modo>/convolve_<modo>`. Por exemplo:

```sh
./bin/seq/convolve_seq -i images/a.jpg -k laplacian -m seq -o saida_seq.png -t metricas_seq.json
./bin/omp/convolve_omp -i images/a.jpg -k blur -m omp -o saida_omp.png
./bin/pthread/convolve_pthread -i images/a.jpg -k sharpen -m pthread -o saida_pthread.png
```

As opções `-i` (imagem) e `-k` (filtro) são obrigatórias. Use `-m` para selecionar `seq`, `omp`, `pthread` ou `cuda`; `-h` mostra a ajuda. `-o` define o PNG e `-t` define o JSON de métricas. Nomes simples, como os dos exemplos, são gravados em `results/`. Para usar subdiretórios fora de `make test-all`, crie os diretórios intermediários antes da execução. Sem `-t`, as métricas ainda são gravadas em `results/metrics.json`. Sem `-o`, o caminho atual do programa resulta em `results/results/resultado.png`.

## Organização

- `src/core/` e `include/core/`: interface de linha de comando, carregamento de imagens, filtros, cronômetro (`timer.c`, agora com `gettimeofday`), convolução sequencial/OpenMP/Pthreads (`convolution.c`), convolução MPI (`convolution_mpi.c`), e os módulos de métricas (`metrics.c`), energia RAPL (`energy.c`) e escrita de CSV (`csv.c`). `matrix.c` continua reservado para desenvolvimento futuro.
- `src/tools/runner.c`: driver dos *cycle tests* (compilado em `bin/runner/runner` e, com CUDA, `bin/runner/runner_cuda`).
- `src/tools/benchmark.c`: driver unificado (`seq -> omp -> pthread -> mpi`) com pipeline encadeado dos 5 filtros e limpeza de cache/RAM, compilado via `make benchmark-mpi`.
- `scripts/run_benchmark.sh` e `scripts/plot_results.py`: automação dos 90 ciclos no container (para `P = 2` e `P = 4`) e geração de tabelas e gráficos comparativos em Python.
- `Dockerfile` e `docker-compose.yml`: definição do container `ambiente_pcd` (4 CPUs, 4 GB RAM, OpenMPI e Python).
- `src/parallel/convolution_cuda.cu`: implementação CUDA. Os arquivos OpenMP e Pthreads neste diretório não são usados pela compilação atual; essas implementações estão em `src/core/convolution.c`.
- `images/a.jpg`: imagem de exemplo usada por `make test-all`.
- `config/defaults.yaml`: proposta de configuração dos experimentos, ainda sem integração com a aplicação.
- `bin/`: executáveis gerados; `results/`: imagens e métricas geradas (JSON por execução única; CSVs de ciclo em `results/csv/`).

## Bibliografia

Títulos traduzidos livremente:

- TOUSIMOJARAD, Ashkan et al. Convolução de imagens 2D com três modelos de programação paralela no Xeon Phi.
- COSTA, Laura Caetano et al. Avaliação de desempenho de *k-means* com CPU e GPU, usando oneAPI e OpenMP, na detecção de intrusões em redes.
- DOS ANJOS, Paulo N. M. et al. Avaliando eficiência energética em padrões de algoritmos para computação científica e de alto desempenho.
