#!/usr/bin/env bash
# run_benchmark.sh — Executa 90 ciclos completos dentro do container Docker
# para P = 2 e P = 4 (threads OpenMP/Pthreads e processos MPI).
#
# Estrutura dos laços (para cada P em PROCS_LIST):
#   for ciclo = 1..90 (novo grupo de processos OS + limpeza de cache/RAM)
#     for imagem em images/ (todas as imagens)
#       seq -> omp -> pthread -> mpi (cada modo aplica os 5 filtros em sequência)
#
# Variáveis configuráveis via ambiente:
#   CYCLES=90                         (número de ciclos externos por configuração P)
#   PROCS_LIST="2 4"                  (lista de P: threads OpenMP/Pthreads e processos MPI)
#   IMAGES_DIR=images                 (pasta de imagens)
#   KERNEL_SIZE=3                     (tamanho do kernel)
#   FLUSH_MB=32                       (buffer de limpeza de cache CPU por modo)
#   MAX_IMAGES=0                      (0 = todas as imagens)
#   CSV_DIR=results/csv               (diretório dos CSVs gerados)
#   PLOTS_DIR=results/plots           (diretório dos gráficos gerados)
#   REPORTS_DIR=results/reports       (diretório das tabelas geradas)
#   RUN_PLOT=1                        (1 = gera tabelas e gráficos ao final)

set -euo pipefail

CYCLES="${CYCLES:-90}"
START_CYCLE="${START_CYCLE:-1}"
PROCS_LIST="${PROCS_LIST:-2 4}"
IMAGES_DIR="${IMAGES_DIR:-images}"
KERNEL_SIZE="${KERNEL_SIZE:-3}"
FLUSH_MB="${FLUSH_MB:-32}"
MAX_IMAGES="${MAX_IMAGES:-0}"
CSV_DIR="${CSV_DIR:-results/csv}"
PLOTS_DIR="${PLOTS_DIR:-results/plots}"
REPORTS_DIR="${REPORTS_DIR:-results/reports}"
RUN_PLOT="${RUN_PLOT:-1}"
RESUME="${RESUME:-0}"

# Garante que os testes ocorram dentro do container (pode ser sobrescrito com ALLOW_HOST=1)
if [ ! -f "/.dockerenv" ] && ! grep -qaE '(docker|containerd|kubepods)' /proc/1/cgroup 2>/dev/null; then
    if [ "${ALLOW_HOST:-0}" != "1" ]; then
        echo "ERRO: Este benchmark deve ser executado DENTRO do container Docker."
        echo "Execute: docker compose up -d && docker compose exec pcd-env bash scripts/run_benchmark.sh"
        exit 1
    fi
fi

# Evita avisos de memória compartilhada (CMA/ptrace) do OpenMPI dentro de containers
export OMPI_MCA_btl_vader_single_copy_mechanism=none
export OMPI_MCA_mpi_yield_when_idle=1
export OMP_PROC_BIND=false

echo "================================================================"
echo "  Benchmark 2D Convolution — seq | omp | pthread | mpi"
echo "================================================================"
echo "  Ciclos externos    : $CYCLES (por configuração de P)"
echo "  Configurações de P : $PROCS_LIST"
echo "  Imagens            : $IMAGES_DIR (max=${MAX_IMAGES}, 0=todas)"
echo "  Kernel size        : ${KERNEL_SIZE}x${KERNEL_SIZE} (5 filtros)"
echo "  Cache flush        : ${FLUSH_MB} MB antes de cada modo"
echo "  CSV dir            : $CSV_DIR"
echo "================================================================"

echo "[1/3] Compilando binário unificado MPI + OpenMP + Pthreads..."
make benchmark-mpi

mkdir -p "$CSV_DIR"

# Testa se o container tem permissão para limpar o page cache do kernel Linux
CAN_DROP_CACHES=0
sync
if sh -c 'echo 3 > /proc/sys/vm/drop_caches' 2>/dev/null; then
    CAN_DROP_CACHES=1
    echo "Limpeza de page cache do kernel (/proc/sys/vm/drop_caches): ATIVA"
else
    echo "Limpeza de page cache do kernel: indisponível (sem privileged); mantendo isolamento por processo OS + flush de cache CPU (${FLUSH_MB} MB) + wipe/malloc_trim."
fi

echo "[2/3] Executando baterias de $CYCLES ciclos para P = ($PROCS_LIST)..."
GLOBAL_START=$(date +%s)
GENERATED_CSVS=()

for PROCS in $PROCS_LIST; do
    CSV_OUT="${CSV_DIR}/benchmark_${CYCLES}_cycles_p${PROCS}.csv"
    GENERATED_CSVS+=("$CSV_OUT")
    export OMP_NUM_THREADS="$PROCS"

    if [ "$RESUME" != "1" ] && [ -f "$CSV_OUT" ]; then
        echo "Removendo CSV anterior: $CSV_OUT"
        rm -f "$CSV_OUT"
    fi

    echo ""
    echo "----------------------------------------------------------------"
    echo "  Iniciando bateria: P = $PROCS ($CYCLES ciclos) -> $CSV_OUT"
    echo "----------------------------------------------------------------"
    BATCH_START=$(date +%s)

    for cycle in $(seq "$START_CYCLE" "$CYCLES"); do
        # Limpa buffers de disco e page cache do kernel entre ciclos
        sync
        if [ "$CAN_DROP_CACHES" -eq 1 ]; then
            echo 3 > /proc/sys/vm/drop_caches 2>/dev/null || true
        fi

        # Cada ciclo roda em um grupo de processos OS completamente novo (RAM 100% limpa)
        mpirun --allow-run-as-root --oversubscribe -np "$PROCS" \
            ./bin/benchmark/benchmark_mpi \
            --cycle "$cycle" \
            --images-dir "$IMAGES_DIR" \
            --threads "$PROCS" \
            --kernel-size "$KERNEL_SIZE" \
            --flush-mb "$FLUSH_MB" \
            --max-images "$MAX_IMAGES" \
            --csv "$CSV_OUT"

        NOW_TS=$(date +%s)
        ELAPSED=$((NOW_TS - BATCH_START))
        DONE_IN_BATCH=$((cycle - START_CYCLE + 1))
        AVG_CYCLE=$((ELAPSED / DONE_IN_BATCH))
        REM_CYCLES=$((CYCLES - cycle))
        ETA=$((AVG_CYCLE * REM_CYCLES))
        echo "  [P=$PROCS] Progresso: $cycle/$CYCLES ciclos | decorrido: ${ELAPSED}s | ETA bateria: ${ETA}s"
    done

    BATCH_TOTAL=$(($(date +%s) - BATCH_START))
    echo "Bateria P=$PROCS concluída em ${BATCH_TOTAL}s. CSV salvo em: $CSV_OUT"
done

GLOBAL_TOTAL=$(($(date +%s) - GLOBAL_START))
echo ""
echo "Todas as baterias concluídas em ${GLOBAL_TOTAL}s."

if [ "$RUN_PLOT" = "1" ]; then
    echo "[3/3] Gerando tabelas e gráficos comparativos em Python..."
    python3 scripts/plot_results.py \
        --csv "${GENERATED_CSVS[@]}" \
        --plots-dir "$PLOTS_DIR" \
        --reports-dir "$REPORTS_DIR"
fi
