
#include <stdio.h>
#include <stdlib.h>

#include "neural_network.h"
#include "nn_gpu.h"


#include <string.h>

// Tipos de activación
#define ACT_RELU      1
#define ACT_SIGMOID   2
#define ACT_TANH      3

// Aplicar activación
__device__ float activation_device(float x, int actfunction)
{
    if (actfunction == ACT_RELU)
        return fmaxf(0.0f, x);

    if (actfunction == ACT_SIGMOID)
        return 1.0f / (1.0f + expf(-x));

    return tanhf(x);
}

// Bias + función de activación
__global__ void bias_activation_kernel(
    const float *z,
    const float *bias,
    float *a,
    int output_size,
    int batch_size,
    int actfunction,
    int linear_output)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total = output_size * batch_size;

    if (idx >= total)
        return;

    // Matriz column-major: fila + columna * leading_dimension
    int neuron = idx % output_size;

    float value = z[idx] + bias[neuron];

    // La última capa es lineal
    if (linear_output)
        a[idx] = value;
    else
        a[idx] = activation_device(value, actfunction);
}

__global__ void backward_delta_kernel(
    const float *d_a,
    const float *d_da,
    const float *d_Y,
    float *d_dz,
    int output_size,
    int batch_size,
    int actfunction,
    int linear_output
)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = output_size * batch_size;

    if (idx >= total)
        return;

    float derivative;

    if (linear_output)
    {
        // dZ = A - Y
        d_dz[idx] = d_a[idx] - d_Y[idx];
        return;
    }

    float a = d_a[idx];

    if (actfunction == ACT_RELU)
        derivative = (a > 0.0f) ? 1.0f : 0.0f;

    else if (actfunction == ACT_SIGMOID)
        derivative = a * (1.0f - a);

    else
        derivative = 1.0f - a * a;

    d_dz[idx] = d_da[idx] * derivative;
}


__global__ void bias_gradient_kernel(
    const float *d_dz,
    float *d_grad_bias,
    int output_size,
    int batch_size
)
{
    int neuron = blockIdx.x;

    extern __shared__ float shared_sum[];

    int tid = threadIdx.x;

    float sum = 0.0f;

    // Cada hilo suma una parte del minibatch
    for (int b = tid; b < batch_size; b += blockDim.x)
    {
        sum += d_dz[neuron + b * output_size];
    }

    shared_sum[tid] = sum;

    __syncthreads();

    // Reducción paralela dentro del bloque
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
        {
            shared_sum[tid] += shared_sum[tid + stride];
        }

        __syncthreads();
    }

    // Un hilo escribe el gradiente promedio
    if (tid == 0)
    {
        d_grad_bias[neuron] =
            shared_sum[0] / batch_size;
    }
}




__global__ void sgd_update_kernel(
    float *parameters,
    const float *gradients,
    int count,
    float learning_rate)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < count) {
        parameters[idx] -= learning_rate * gradients[idx];
    }
}

__global__ void loss_kernel(
    const float *predictions,
    const float *targets,
    float *loss,
    int output_size,
    int batch_size)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    int total = output_size * batch_size;

    if (idx >= total)
        return;

    float error = predictions[idx] - targets[idx];

    float value = 0.5f * error * error / output_size;

    atomicAdd(loss, value);
}

int NN_backward_gpu(
    NeuralNetworkGPU *gpu,
    int batch_start,
    int batch_size,
    int actfunction
)
{
    if (gpu == NULL ||
        !gpu->initialized ||
        gpu->d_X == NULL ||
        gpu->d_Y == NULL ||
        batch_start < 0 ||
        batch_size <= 0 ||
        batch_size > gpu->batch_capacity ||
        batch_start + batch_size > gpu->n_examples)
    {
        return -1;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    int last = gpu->num_layers - 1;

    int threads = 256;

    /*
        ======================================
        BACKPROPAGATION: ULTIMA CAPA A PRIMERA
        ======================================
    */

    for (int l = last; l >= 0; l--)
    {
        DenseLayerGPU *L = &gpu->layers[l];

        int in  = L->input_size;
        int out = L->output_size;

        int linear_output = (l == last);

        /*
            ==================================
            1. CALCULAR dZ
            ==================================
        */

        const float *dY = gpu->d_Y +
            (size_t)batch_start * gpu->output_size;

        int total = out * batch_size;

        int blocks = (total + threads - 1) / threads;

        backward_delta_kernel<<<blocks, threads>>>(
            L->d_a,
            L->d_da,
            dY,
            L->d_dz,
            out,
            batch_size,
            actfunction,
            linear_output
        );

        cudaError_t err = cudaGetLastError();

        if (err != cudaSuccess)
        {
            printf("Error calculando dZ capa %d: %s\n",
                   l, cudaGetErrorString(err));
            return -1;
        }

        /*
            ==================================
            2. CALCULAR GRADIENTE DE PESOS
            ==================================

            dW = dZ * A_anterior^T / batch_size
        */

        const float *A_prev;

        if (l == 0)
        {
            A_prev = gpu->d_X +
                (size_t)batch_start * gpu->input_size;
        }
        else
        {
            A_prev = gpu->layers[l - 1].d_a;
        }

        float scale = 1.0f / batch_size;

        cublasStatus_t status = cublasSgemm(
            gpu->handle,
            CUBLAS_OP_N,
            CUBLAS_OP_T,
            out,
            in,
            batch_size,
            &scale,
            L->d_dz,
            out,
            A_prev,
            in,
            &beta,
            L->d_grad_weights,
            out
        );

        if (status != CUBLAS_STATUS_SUCCESS)
        {
            printf("Error calculando gradiente de pesos capa %d: %d\n",
                   l, (int)status);
            return -1;
        }

        /*
            ==================================
            3. CALCULAR GRADIENTE DE BIAS
            ==================================
        */

        int bias_threads = 256;

        bias_gradient_kernel<<<
            out,
            bias_threads,
            bias_threads * sizeof(float)
        >>>(
            L->d_dz,
            L->d_grad_bias,
            out,
            batch_size
        );

        err = cudaGetLastError();

        if (err != cudaSuccess)
        {
            printf("Error calculando gradiente bias capa %d: %s\n",
                   l, cudaGetErrorString(err));
            return -1;
        }

        /*
            ==================================
            4. PROPAGAR GRADIENTE HACIA ATRAS
            ==================================

            dA_anterior = W^T * dZ
        */

        if (l > 0)
        {
            DenseLayerGPU *Prev = &gpu->layers[l - 1];

            status = cublasSgemm(
                gpu->handle,
                CUBLAS_OP_T,
                CUBLAS_OP_N,
                in,
                batch_size,
                out,
                &alpha,
                L->d_weights,
                out,
                L->d_dz,
                out,
                &beta,
                Prev->d_da,
                in
            );

            if (status != CUBLAS_STATUS_SUCCESS)
            {
                printf("Error propagando gradiente capa %d: %d\n",
                       l, (int)status);
                return -1;
            }
        }
    }

    return 0;
}

int NN_gpu_update(
    NeuralNetworkGPU *gpu,
    float learning_rate)
{
    if (gpu == NULL || !gpu->initialized) {
        return -1;
    }

    const int threads = 256;

    for (int l = 0; l < gpu->num_layers; l++) {

        DenseLayerGPU *layer = &gpu->layers[l];

        // Actualizar pesos
        int weight_count =
            layer->input_size * layer->output_size;

        int blocks_weights =
            (weight_count + threads - 1) / threads;

        sgd_update_kernel<<<blocks_weights, threads>>>(
            layer->d_weights,
            layer->d_grad_weights,
            weight_count,
            learning_rate
        );

        if (cudaGetLastError() != cudaSuccess) {
            return -1;
        }

        // Actualizar sesgos
        int bias_count = layer->output_size;

        int blocks_bias =
            (bias_count + threads - 1) / threads;

        sgd_update_kernel<<<blocks_bias, threads>>>(
            layer->d_bias,
            layer->d_grad_bias,
            bias_count,
            learning_rate
        );

        if (cudaGetLastError() != cudaSuccess) {
            return -1;
        }
    }

    return 0;
}

int NN_gpu_batch_loss(
    NeuralNetworkGPU *gpu,
    int batch_start,
    int batch_size,
    float *host_loss)
{
    if (gpu == NULL ||
        !gpu->initialized ||
        gpu->d_loss == NULL ||
        host_loss == NULL ||
        batch_start < 0 ||
        batch_size <= 0 ||
        batch_size > gpu->batch_capacity ||
        batch_start + batch_size > gpu->n_examples)
    {
        return -1;
    }

    DenseLayerGPU *last_layer =
        &gpu->layers[gpu->num_layers - 1];

    int output_size = gpu->output_size;

    const float *targets =
        gpu->d_Y + (size_t)batch_start * output_size;

    // Reiniciar acumulador
    cudaError_t err = cudaMemset(
        gpu->d_loss,
        0,
        sizeof(float)
    );

    if (err != cudaSuccess)
        return -1;

    int total = output_size * batch_size;

    int threads = 256;
    int blocks = (total + threads - 1) / threads;

    loss_kernel<<<blocks, threads>>>(
        last_layer->d_a,
        targets,
        gpu->d_loss,
        output_size,
        batch_size
    );

    err = cudaGetLastError();

    if (err != cudaSuccess)
        return -1;

    err = cudaMemcpy(
        host_loss,
        gpu->d_loss,
        sizeof(float),
        cudaMemcpyDeviceToHost
    );

    if (err != cudaSuccess)
        return -1;

    return 0;
}

int NN_gpu_forward(
    NeuralNetworkGPU *gpu,
    int batch_start,
    int batch_size,
    int actfunction)
{
    if (gpu == NULL ||
        !gpu->initialized ||
        gpu->d_X == NULL ||
        batch_start < 0 ||
        batch_size <= 0 ||
        batch_size > gpu->batch_capacity ||
        batch_start + batch_size > gpu->n_examples)
    {
        return -1;
    }

    const float alpha = 1.0f;
    const float beta  = 0.0f;

    for (int l = 0; l < gpu->num_layers; l++)
    {
        DenseLayerGPU *L = &gpu->layers[l];

        int in  = L->input_size;
        int out = L->output_size;

        // Entrada de la primera capa:
        // dataset GPU.
        //
        // Entrada de las siguientes:
        // activaciones de la capa anterior.

        const float *A;

        if (l == 0)
        {
            A = gpu->d_X +
                (size_t)batch_start * gpu->input_size;
        }
        else
        {
            A = gpu->layers[l - 1].d_a;
        }

        /*
            Z = W * A

            W: out x in
            A: in  x batch_size
            Z: out x batch_size
        */

        cublasStatus_t status = cublasSgemm(
            gpu->handle,
            CUBLAS_OP_N,
            CUBLAS_OP_N,
            out,
            batch_size,
            in,
            &alpha,
            L->d_weights,
            out,
            A,
            in,
            &beta,
            L->d_z,
            out
        );

        if (status != CUBLAS_STATUS_SUCCESS)
        {
            printf(
                "Error cuBLAS en forward, capa %d. Codigo: %d\n",
                l,
                (int)status
            );

            return -1;
        }

        // Aplicar bias y activación
        int total = out * batch_size;

        int threads = 256;
        int blocks = (total + threads - 1) / threads;

        int linear_output = (l == gpu->num_layers - 1);

        bias_activation_kernel<<<blocks, threads>>>(
            L->d_z,
            L->d_bias,
            L->d_a,
            out,
            batch_size,
            actfunction,
            linear_output
        );

        cudaError_t err = cudaGetLastError();

        if (err != cudaSuccess)
        {
            printf(
                "Error en kernel de activacion, capa %d: %s\n",
                l,
                cudaGetErrorString(err)
            );

            return -1;
        }
    }

    return 0;
}