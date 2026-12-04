/* convolution.h — convolution compute engine interface.
 *
 * Public interface for the convolution module: the general and separable
 * convolution routines. This is the compute-heavy core intended to be
 * parallelized later (OpenMP / Pthreads / CUDA / MPI).
 *
 * The module owner defines the function signatures here.
 */
#ifndef CONVOLUTION_H
#define CONVOLUTION_H

#include "image.h"
#include "kernel.h"

#ifdef __cplusplus
extern "C" {
#endif

// Funções sequenciais e paralelas (implementadas em src/core e src/parallel)
void apply_convolution_sequential(Image *input, Kernel *kernel, Image *output);
void apply_convolution_openmp(Image *input, Kernel *kernel, Image *output);
void apply_convolution_pthread(Image *input, Kernel *kernel, Image *output);
void apply_convolution_cuda(Image *input, Kernel *kernel, Image *output);
void apply_convolution_mpi(Image *input, Kernel *kernel, Image *output);

/* Número de threads usado pelos backends OpenMP e Pthreads. Padrão: 4.
 * O valor é fixado (clamp) a um mínimo de 1. Não afeta seq nem CUDA. */
void convolution_set_num_threads(int n);
int convolution_get_num_threads(void);

#ifdef __cplusplus
}
#endif

#endif /* CONVOLUTION_H */
