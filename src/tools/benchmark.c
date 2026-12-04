/* benchmark.c — driver de benchmark unificado (seq -> omp -> pthread -> mpi).
 *
 * Executa UM ciclo completo (identificado por -r <cycle>) percorrendo TODAS as
 * imagens de um diretório. Para cada imagem, aplica os 5 filtros convolucionais
 * em sequência (pipeline encadeado: laplacian -> sobel_h -> sobel_v -> sharpen
 * -> blur), rodando os modos na ordem exata:
 *     1. seq     (serial, P = 1)
 *     2. omp     (OpenMP, P = threads)
 *     3. pthread (Pthreads, P = threads)
 *     4. mpi     (MPI, P = num_procs)
 *
 * Limpeza de memória e cache:
 *   - O laço externo de 90 ciclos é conduzido por scripts/run_benchmark.sh, que
 *     inicia um novo grupo de processos OS (mpirun) a cada ciclo e limpa o page
 *     cache do Linux (/proc/sys/vm/drop_caches) entre ciclos.
 *   - Antes de cada modo, os buffers anteriores são zerados, liberados (free +
 *     malloc_trim(0)), o cache da CPU (L1/L2/L3) é limpo com um buffer de
 *     varredura (--flush-mb) e a imagem é recarregada do disco fora do timer.
 *   - Durante seq/omp/pthread, os ranks MPI trabalhadores (rank > 0) dormem em
 *     read() bloqueante num FIFO (0% CPU) para não competir com o rank 0.
 */

#define _GNU_SOURCE

#include "image.h"
#include "kernel.h"
#include "convolution.h"
#include "timer.h"
#include "metrics.h"
#include "energy.h"
#include "csv.h"

#include <mpi.h>

#include <ctype.h>
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <getopt.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

#ifdef __GLIBC__
#include <malloc.h>
#endif

#define NUM_KERNELS 5
#define PIPELINE_KERNEL_LABEL "all_5_pipeline"
#define DEFAULT_KERNEL_SIZE 3
#define DEFAULT_FLUSH_MB 32

static volatile unsigned char g_cache_sink = 0;

typedef struct {
    int cycle;
    const char *images_dir;
    const char *csv_path;
    int threads;
    int kernel_size;
    int flush_mb;
    int max_images;
} BenchOpts;

static int ends_with_ci(const char *str, const char *suffix) {
    size_t slen = strlen(str);
    size_t suflen = strlen(suffix);
    if (slen < suflen) return 0;
    const char *p = str + (slen - suflen);
    for (size_t i = 0; i < suflen; i++) {
        if (tolower((unsigned char)p[i]) != tolower((unsigned char)suffix[i])) {
            return 0;
        }
    }
    return 1;
}

static int is_supported_image(const char *name) {
    if (!name || name[0] == '.') return 0;
    return ends_with_ci(name, ".bmp") ||
           ends_with_ci(name, ".ppm") ||
           ends_with_ci(name, ".pgm") ||
           ends_with_ci(name, ".png") ||
           ends_with_ci(name, ".jpg") ||
           ends_with_ci(name, ".jpeg");
}

static int cmp_str_ptr(const void *a, const void *b) {
    const char *sa = *(const char *const *)a;
    const char *sb = *(const char *const *)b;
    return strcmp(sa, sb);
}

static int list_images(const char *dir_path, char ***out_paths, int *out_count) {
    DIR *dir = opendir(dir_path);
    if (!dir) {
        fprintf(stderr, "Erro ao abrir diretório de imagens '%s': %s\n",
                dir_path, strerror(errno));
        return -1;
    }

    size_t cap = 128;
    size_t count = 0;
    char **paths = (char **)malloc(cap * sizeof(char *));
    if (!paths) {
        closedir(dir);
        return -1;
    }

    struct dirent *ent;
    while ((ent = readdir(dir)) != NULL) {
        if (!is_supported_image(ent->d_name)) continue;

        size_t len = strlen(dir_path) + 1 + strlen(ent->d_name) + 1;
        char *full = (char *)malloc(len);
        if (!full) {
            closedir(dir);
            return -1;
        }
        snprintf(full, len, "%s/%s", dir_path, ent->d_name);

        struct stat st;
        if (stat(full, &st) != 0 || !S_ISREG(st.st_mode)) {
            free(full);
            continue;
        }

        if (count == cap) {
            cap *= 2;
            char **tmp = (char **)realloc(paths, cap * sizeof(char *));
            if (!tmp) {
                free(full);
                closedir(dir);
                return -1;
            }
            paths = tmp;
        }
        paths[count++] = full;
    }
    closedir(dir);

    qsort(paths, count, sizeof(char *), cmp_str_ptr);
    *out_paths = paths;
    *out_count = (int)count;
    return 0;
}

static void free_image_list(char **paths, int count) {
    if (!paths) return;
    for (int i = 0; i < count; i++) {
        free(paths[i]);
    }
    free(paths);
}

/* Zera explicitamente a RAM da imagem, libera o bloco e devolve páginas ao SO. */
static void wipe_and_free_image(Image *img) {
    if (img && img->data) {
        size_t bytes = (size_t)img->width * (size_t)img->height * 3ULL * sizeof(float);
        memset(img->data, 0, bytes);
        free(img->data);
        img->data = NULL;
    }
    if (img) {
        img->width = 0;
        img->height = 0;
    }
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}

/* Evicta linhas dos caches L1/L2/L3 tocando um buffer maior que a LLC e libera a RAM. */
static void flush_cpu_cache_and_ram(int flush_mb) {
    if (flush_mb > 0) {
        size_t bytes = (size_t)flush_mb * 1024ULL * 1024ULL;
        unsigned char *buf = (unsigned char *)malloc(bytes);
        if (buf) {
            unsigned char acc = 0;
            for (size_t i = 0; i < bytes; i += 64) {
                buf[i] = (unsigned char)(i & 0xFF);
                acc ^= buf[i];
            }
            g_cache_sink = acc;
            free(buf);
        }
    }
#ifdef __GLIBC__
    malloc_trim(0);
#endif
}

static ssize_t read_byte_retry(int fd, unsigned char *out) {
    ssize_t n;
    do {
        n = read(fd, out, 1);
    } while (n < 0 && errno == EINTR);
    return n;
}

static ssize_t write_byte_retry(int fd, unsigned char val) {
    ssize_t n;
    do {
        n = write(fd, &val, 1);
    } while (n < 0 && errno == EINTR);
    return n;
}

static void record_pipeline_metrics(FILE *csv, const char *mode, const char *img_path,
                                    int w, int h, int kernel_size, int cycle,
                                    int p_value, double elapsed, double energy_j,
                                    double t_seq) {
    /* 5 filtros aplicados em sequência => 5x o total de FLOPs de 1 convolução */
    double total_flops = (double)NUM_KERNELS * metrics_total_flops(w, h, 3, kernel_size);
    double flops = (elapsed > 0.0) ? (total_flops / elapsed) : 0.0;
    double mflops = metrics_mflops(flops);
    double avg_power = metrics_avg_power(energy_j, elapsed);
    double mpw = metrics_mflops_per_watt(mflops, avg_power);
    double speedup = (strcmp(mode, "seq") == 0) ? 1.0 : metrics_speedup(t_seq, elapsed);
    double efficiency = metrics_efficiency(speedup, p_value);

    Metrics m = {
        .mode = mode,
        .image = img_path,
        .image_w = w,
        .image_h = h,
        .kernel = PIPELINE_KERNEL_LABEL,
        .kernel_size = kernel_size,
        .run_index = cycle,
        .threads_p = p_value,
        .time_s = elapsed,
        .flops = flops,
        .mflops = mflops,
        .energy_joules = energy_j,
        .avg_power_w = avg_power,
        .mflops_per_watt = mpw,
        .speedup = speedup,
        .efficiency = efficiency
    };
    csv_append_row(csv, &m);
}

static void print_usage(const char *prog) {
    printf("Uso: mpirun -np <P> %s [opções]\n", prog);
    printf("  -r, --cycle <N>        Índice do ciclo atual (1..90; padrão: 1)\n");
    printf("  -d, --images-dir <DIR> Diretório de imagens (padrão: images)\n");
    printf("  -c, --csv <ARQ>        Arquivo CSV de saída (padrão: results/csv/benchmark_90_cycles.csv)\n");
    printf("  -p, --threads <P>      Threads para OpenMP/Pthreads (padrão: num_procs MPI)\n");
    printf("  -s, --kernel-size <K>  Tamanho do kernel ímpar (padrão: 3)\n");
    printf("  -f, --flush-mb <MB>    Buffer em MB para flush de cache antes de cada modo (padrão: %d)\n", DEFAULT_FLUSH_MB);
    printf("  -m, --max-images <N>   Limitar quantidade de imagens (0 = todas; padrão: 0)\n");
    printf("  -h, --help             Exibir esta ajuda\n");
}

int main(int argc, char **argv) {
    MPI_Init(&argc, &argv);

    int rank = 0;
    int num_procs = 1;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    BenchOpts opts = {
        .cycle = 1,
        .images_dir = "images",
        .csv_path = "results/csv/benchmark_90_cycles.csv",
        .threads = num_procs,
        .kernel_size = DEFAULT_KERNEL_SIZE,
        .flush_mb = DEFAULT_FLUSH_MB,
        .max_images = 0
    };

    static struct option long_opts[] = {
        {"cycle",       required_argument, 0, 'r'},
        {"images-dir",  required_argument, 0, 'd'},
        {"csv",         required_argument, 0, 'c'},
        {"threads",     required_argument, 0, 'p'},
        {"kernel-size", required_argument, 0, 's'},
        {"flush-mb",    required_argument, 0, 'f'},
        {"max-images",  required_argument, 0, 'm'},
        {"help",        no_argument,       0, 'h'},
        {0, 0, 0, 0}
    };

    int opt;
    while ((opt = getopt_long(argc, argv, "r:d:c:p:s:f:m:h", long_opts, NULL)) != -1) {
        switch (opt) {
            case 'r': opts.cycle = atoi(optarg); break;
            case 'd': opts.images_dir = optarg; break;
            case 'c': opts.csv_path = optarg; break;
            case 'p': opts.threads = atoi(optarg); break;
            case 's': opts.kernel_size = atoi(optarg); break;
            case 'f': opts.flush_mb = atoi(optarg); break;
            case 'm': opts.max_images = atoi(optarg); break;
            case 'h':
                if (rank == 0) print_usage(argv[0]);
                MPI_Finalize();
                return 0;
            default:
                if (rank == 0) print_usage(argv[0]);
                MPI_Finalize();
                return 1;
        }
    }

    if (opts.cycle < 1 || opts.threads < 1 || opts.kernel_size <= 0 || opts.kernel_size % 2 == 0) {
        if (rank == 0) {
            fprintf(stderr, "Erro: parâmetros inválidos (cycle=%d, threads=%d, kernel_size=%d)\n",
                    opts.cycle, opts.threads, opts.kernel_size);
        }
        MPI_Finalize();
        return 1;
    }

    /* Configura FIFOs para que ranks trabalhadores durmam (0% CPU) durante seq/omp/pthread */
    int root_pid = 0;
    if (rank == 0) {
        root_pid = (int)getpid();
    }
    MPI_Bcast(&root_pid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    char my_fifo_path[256] = {0};
    int my_wake_fd = -1;
    int *worker_fds = NULL;

    if (num_procs > 1) {
        if (rank > 0) {
            snprintf(my_fifo_path, sizeof(my_fifo_path),
                     "/tmp/pcd_bench_%d_%d.fifo", root_pid, rank);
            unlink(my_fifo_path);
            if (mkfifo(my_fifo_path, 0600) != 0) {
                fprintf(stderr, "Rank %d: erro em mkfifo(%s): %s\n",
                        rank, my_fifo_path, strerror(errno));
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        }

        MPI_Barrier(MPI_COMM_WORLD);

        if (rank > 0) {
            do {
                my_wake_fd = open(my_fifo_path, O_RDONLY);
            } while (my_wake_fd < 0 && errno == EINTR);
            if (my_wake_fd < 0) {
                fprintf(stderr, "Rank %d: erro ao abrir FIFO para leitura: %s\n",
                        rank, strerror(errno));
                MPI_Abort(MPI_COMM_WORLD, 1);
            }
        } else {
            worker_fds = (int *)malloc((size_t)num_procs * sizeof(int));
            for (int r = 0; r < num_procs; r++) worker_fds[r] = -1;
            for (int r = 1; r < num_procs; r++) {
                char path[256];
                snprintf(path, sizeof(path), "/tmp/pcd_bench_%d_%d.fifo", root_pid, r);
                do {
                    worker_fds[r] = open(path, O_WRONLY);
                } while (worker_fds[r] < 0 && errno == EINTR);
                if (worker_fds[r] < 0) {
                    fprintf(stderr, "Rank 0: erro ao abrir FIFO do rank %d: %s\n",
                            r, strerror(errno));
                    MPI_Abort(MPI_COMM_WORLD, 1);
                }
            }
        }
    }

    /* Loop dos ranks trabalhadores (rank > 0): dormem até receber sinal para o pipeline MPI */
    if (rank > 0) {
        unsigned char cmd = 0;
        for (;;) {
            ssize_t n = read_byte_retry(my_wake_fd, &cmd);
            if (n <= 0 || cmd == 0) {
                break;
            }
            flush_cpu_cache_and_ram(opts.flush_mb);
            MPI_Barrier(MPI_COMM_WORLD);

            /* Executa os 5 filtros encadeados em sequência junto com o rank 0 */
            for (int f = 0; f < NUM_KERNELS; f++) {
                Image dummy_in = {0, 0, NULL};
                Image dummy_out = {0, 0, NULL};
                Kernel dummy_k;
                memset(&dummy_k, 0, sizeof(dummy_k));

                apply_convolution_mpi(&dummy_in, &dummy_k, &dummy_out);
                free_image(&dummy_out);
            }

            MPI_Barrier(MPI_COMM_WORLD);
#ifdef __GLIBC__
            malloc_trim(0);
#endif
        }

        close(my_wake_fd);
        unlink(my_fifo_path);
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Finalize();
        return 0;
    }

    /* --- RANK 0: coordena o ciclo inteiro --- */
    char **image_paths = NULL;
    int image_count = 0;
    if (list_images(opts.images_dir, &image_paths, &image_count) != 0 || image_count == 0) {
        fprintf(stderr, "Erro: nenhuma imagem encontrada em '%s'\n", opts.images_dir);
        if (worker_fds) {
            for (int r = 1; r < num_procs; r++) {
                write_byte_retry(worker_fds[r], 0);
                close(worker_fds[r]);
            }
            free(worker_fds);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Finalize();
        return 1;
    }

    int total_images = image_count;
    if (opts.max_images > 0 && opts.max_images < image_count) {
        image_count = opts.max_images;
    }

    FILE *csv = csv_open(opts.csv_path);
    if (!csv) {
        fprintf(stderr, "Erro: não foi possível abrir o CSV '%s'\n", opts.csv_path);
        free_image_list(image_paths, total_images);
        if (worker_fds) {
            for (int r = 1; r < num_procs; r++) {
                write_byte_retry(worker_fds[r], 0);
                close(worker_fds[r]);
            }
            free(worker_fds);
        }
        MPI_Barrier(MPI_COMM_WORLD);
        MPI_Finalize();
        return 1;
    }

    Kernel filters[NUM_KERNELS];
    get_convolution_filters(filters);
    for (int f = 0; f < NUM_KERNELS; f++) {
        filters[f].size = opts.kernel_size;
    }

    convolution_set_num_threads(opts.threads);

    Timer cycle_timer;
    timer_start(&cycle_timer);

    for (int i = 0; i < image_count; i++) {
        const char *img_path = image_paths[i];
        double t_seq = METRIC_NA;

        /* 1) MODO SEQUENCIAL — 5 filtros aplicados em sequência (pipeline) */
        {
            flush_cpu_cache_and_ram(opts.flush_mb);
            Image cur = load_image(img_path);
            if (!cur.data) {
                fprintf(stderr, "Aviso: falha ao carregar '%s', pulando.\n", img_path);
                continue;
            }
            int w = cur.width, h = cur.height;

            EnergySample eb = energy_read();
            Timer t;
            timer_start(&t);
            for (int f = 0; f < NUM_KERNELS; f++) {
                Image next = {0, 0, NULL};
                apply_convolution_sequential(&cur, &filters[f], &next);
                free_image(&cur);
                cur = next;
            }
            t_seq = timer_stop(&t);
            EnergySample ee = energy_read();

            double ej = energy_delta_joules(&eb, &ee);
            if (ej < 0.0) ej = METRIC_NA;

            record_pipeline_metrics(csv, "seq", img_path, w, h, opts.kernel_size,
                                    opts.cycle, 1, t_seq, ej, t_seq);

            wipe_and_free_image(&cur);
        }

        /* 2) MODO OPENMP — 5 filtros aplicados em sequência (pipeline) */
        {
            flush_cpu_cache_and_ram(opts.flush_mb);
            Image cur = load_image(img_path);
            if (!cur.data) continue;
            int w = cur.width, h = cur.height;

            EnergySample eb = energy_read();
            Timer t;
            timer_start(&t);
            for (int f = 0; f < NUM_KERNELS; f++) {
                Image next = {0, 0, NULL};
                apply_convolution_openmp(&cur, &filters[f], &next);
                free_image(&cur);
                cur = next;
            }
            double elapsed = timer_stop(&t);
            EnergySample ee = energy_read();

            double ej = energy_delta_joules(&eb, &ee);
            if (ej < 0.0) ej = METRIC_NA;

            record_pipeline_metrics(csv, "omp", img_path, w, h, opts.kernel_size,
                                    opts.cycle, opts.threads, elapsed, ej, t_seq);

            wipe_and_free_image(&cur);
        }

        /* 3) MODO PTHREADS — 5 filtros aplicados em sequência (pipeline) */
        {
            flush_cpu_cache_and_ram(opts.flush_mb);
            Image cur = load_image(img_path);
            if (!cur.data) continue;
            int w = cur.width, h = cur.height;

            EnergySample eb = energy_read();
            Timer t;
            timer_start(&t);
            for (int f = 0; f < NUM_KERNELS; f++) {
                Image next = {0, 0, NULL};
                apply_convolution_pthread(&cur, &filters[f], &next);
                free_image(&cur);
                cur = next;
            }
            double elapsed = timer_stop(&t);
            EnergySample ee = energy_read();

            double ej = energy_delta_joules(&eb, &ee);
            if (ej < 0.0) ej = METRIC_NA;

            record_pipeline_metrics(csv, "pthread", img_path, w, h, opts.kernel_size,
                                    opts.cycle, opts.threads, elapsed, ej, t_seq);

            wipe_and_free_image(&cur);
        }

        /* 4) MODO MPI — 5 filtros aplicados em sequência (pipeline) */
        {
            if (worker_fds) {
                for (int r = 1; r < num_procs; r++) {
                    write_byte_retry(worker_fds[r], 1);
                }
            }

            flush_cpu_cache_and_ram(opts.flush_mb);
            Image cur = load_image(img_path);
            int w = cur.width, h = cur.height;
            int valid = (cur.data != NULL);

            MPI_Barrier(MPI_COMM_WORLD);
            EnergySample eb = energy_read();
            Timer t;
            timer_start(&t);
            for (int f = 0; f < NUM_KERNELS; f++) {
                Image next = {0, 0, NULL};
                apply_convolution_mpi(&cur, &filters[f], &next);
                free_image(&cur);
                cur = next;
            }
            MPI_Barrier(MPI_COMM_WORLD);
            double elapsed = timer_stop(&t);
            EnergySample ee = energy_read();

            if (valid) {
                double ej = energy_delta_joules(&eb, &ee);
                if (ej < 0.0) ej = METRIC_NA;

                record_pipeline_metrics(csv, "mpi", img_path, w, h, opts.kernel_size,
                                        opts.cycle, num_procs, elapsed, ej, t_seq);
            }

            wipe_and_free_image(&cur);
        }

        fflush(csv);
    }

    double cycle_elapsed = timer_stop(&cycle_timer);
    printf("[Ciclo %02d | P=%d] Concluído (%d imagens x pipeline 5 filtros x 4 modos) em %.2f s\n",
           opts.cycle, num_procs, image_count, cycle_elapsed);
    fflush(stdout);

    csv_close(csv);
    free_image_list(image_paths, total_images);

    if (worker_fds) {
        for (int r = 1; r < num_procs; r++) {
            write_byte_retry(worker_fds[r], 0);
            close(worker_fds[r]);
        }
        free(worker_fds);
    }

    MPI_Barrier(MPI_COMM_WORLD);
    MPI_Finalize();
    return 0;
}
