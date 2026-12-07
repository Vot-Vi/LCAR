
#ifndef NN_GPU_H
#define NN_GPU_H

#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stddef.h>
#include "neural_network.h"

/*
    Estructura de una capa Dense almacenada en GPU.
*/
typedef struct {

    int input_size;
    int output_size;

    // Parámetros
    float *d_weights;
    float *d_bias;

    // Gradientes
    float *d_grad_weights;
    float *d_grad_bias;

    // Buffers para minibatches
    float *d_a;
    float *d_z;
    float *d_da;
    float *d_dz;

} DenseLayerGPU;


/*
    Estructura completa de la red neuronal en GPU.
*/
typedef struct {

    int num_layers;
    int batch_capacity;

    int input_size;
    int output_size;

    DenseLayerGPU *layers;

    // Dataset completo en GPU
    float *d_X;
    float *d_Y;

    // Acumulador de perdida
    float *d_loss;

    int n_examples;

    // Contexto de cuBLAS
    cublasHandle_t handle;

    int initialized;

    int handle_created;

} NeuralNetworkGPU;


/*
    Funciones de administración de memoria.
*/

int NN_gpu_init(
    NeuralNetworkGPU *gpu,
    const NeuralNetwork *cpu,
    int batch_capacity
);

int NN_gpu_upload_weights(
    NeuralNetworkGPU *gpu,
    const NeuralNetwork *cpu
);

int NN_gpu_upload_dataset(
    NeuralNetworkGPU *gpu,
    const NeuralNetwork *cpu,
    const float *X,
    const float *Y,
    int n_examples
);

void NN_gpu_free(NeuralNetworkGPU *gpu);

int NN_gpu_forward(
    NeuralNetworkGPU *gpu,
    int batch_start,
    int batch_size,
    int actfunction
);

int NN_backward_gpu(
    NeuralNetworkGPU *gpu,
    int batch_start,
    int batch_size,
    int actfunction
);

int NN_gpu_update(NeuralNetworkGPU*, float);

int NN_gpu_batch_loss(
    NeuralNetworkGPU *gpu,
    int batch_start,
    int batch_size,
    float *host_loss
);

#endif
