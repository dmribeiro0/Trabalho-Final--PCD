#include "../include/convolution.h"
#include <mpi.h>
#include <stdlib.h>
#include <string.h>

void apply_convolution_mpi(Image *input, Kernel *kernel, Image *output) {
    int rank, num_procs;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &num_procs);

    int w = 0;
    int h = 0;
    int k_size = 0;

    if (rank == 0) {
        w = input->width;
        h = input->height;
        k_size = kernel->size;
    }

    MPI_Bcast(&w, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&h, 1, MPI_INT, 0, MPI_COMM_WORLD);
    MPI_Bcast(&k_size, 1, MPI_INT, 0, MPI_COMM_WORLD);

    if (w <= 0 || h <= 0 || k_size <= 0) {
        if (output != NULL) {
            output->width = 0;
            output->height = 0;
            output->data = NULL;
        }
        return;
    }

    int k_radius = k_size / 2;
    int k_area = k_size * k_size;

    float *k_data = (float *)malloc((size_t)k_area * sizeof(float));
    if (rank == 0) {
        memcpy(k_data, kernel->data, (size_t)k_area * sizeof(float));
    }
    MPI_Bcast(k_data, k_area, MPI_FLOAT, 0, MPI_COMM_WORLD);

    if (rank == 0) {
        output->width = w;
        output->height = h;
        output->data = (float *)malloc((size_t)w * h * 3 * sizeof(float));
    } else if (output != NULL) {
        output->width = 0;
        output->height = 0;
        output->data = NULL;
    }

    int row_elems = w * 3;
    int base_rows = h / num_procs;
    int rem_rows = h % num_procs;

    int *send_counts = (int *)malloc((size_t)num_procs * sizeof(int));
    int *send_displs = (int *)malloc((size_t)num_procs * sizeof(int));
    int *recv_counts = (int *)malloc((size_t)num_procs * sizeof(int));
    int *recv_displs = (int *)malloc((size_t)num_procs * sizeof(int));

    for (int r = 0; r < num_procs; r++) {
        int r_rows = base_rows + (r < rem_rows ? 1 : 0);
        int r_start_y = r * base_rows + (r < rem_rows ? r : rem_rows);

        recv_counts[r] = r_rows * row_elems;
        recv_displs[r] = r_start_y * row_elems;

        if (r_rows > 0) {
            int in_start = r_start_y - k_radius;
            if (in_start < 0) in_start = 0;
            int in_end = r_start_y + r_rows + k_radius;
            if (in_end > h) in_end = h;

            send_counts[r] = (in_end - in_start) * row_elems;
            send_displs[r] = in_start * row_elems;
        } else {
            send_counts[r] = 0;
            send_displs[r] = 0;
        }
    }

    int local_rows = base_rows + (rank < rem_rows ? 1 : 0);
    int local_start_y = rank * base_rows + (rank < rem_rows ? rank : rem_rows);
    int local_in_start_y = local_start_y - k_radius;
    if (local_in_start_y < 0) local_in_start_y = 0;

    int local_in_count = send_counts[rank];
    int local_out_count = recv_counts[rank];

    float *local_in = local_in_count > 0
        ? (float *)malloc((size_t)local_in_count * sizeof(float))
        : NULL;
    float *local_out = local_out_count > 0
        ? (float *)malloc((size_t)local_out_count * sizeof(float))
        : NULL;

    MPI_Scatterv(
        rank == 0 ? input->data : NULL,
        send_counts,
        send_displs,
        MPI_FLOAT,
        local_in,
        local_in_count,
        MPI_FLOAT,
        0,
        MPI_COMM_WORLD
    );

    for (int ly = 0; ly < local_rows; ly++) {
        int gy = local_start_y + ly;
        for (int x = 0; x < w; x++) {
            for (int c = 0; c < 3; c++) {
                float sum = 0.0f;

                for (int ky = -k_radius; ky <= k_radius; ky++) {
                    int py = gy + ky;
                    if (py >= 0 && py < h) {
                        int local_py = py - local_in_start_y;
                        for (int kx = -k_radius; kx <= k_radius; kx++) {
                            int px = x + kx;
                            if (px >= 0 && px < w) {
                                float pixel_val = local_in[(local_py * w + px) * 3 + c];
                                float weight = k_data[(ky + k_radius) * k_size + (kx + k_radius)];
                                sum += pixel_val * weight;
                            }
                        }
                    }
                }
                local_out[(ly * w + x) * 3 + c] = sum;
            }
        }
    }

    MPI_Gatherv(
        local_out,
        local_out_count,
        MPI_FLOAT,
        rank == 0 ? output->data : NULL,
        recv_counts,
        recv_displs,
        MPI_FLOAT,
        0,
        MPI_COMM_WORLD
    );

    free(local_in);
    free(local_out);
    free(send_counts);
    free(send_displs);
    free(recv_counts);
    free(recv_displs);
    free(k_data);
}
