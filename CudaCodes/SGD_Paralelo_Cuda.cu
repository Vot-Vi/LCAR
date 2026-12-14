#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <omp.h>

#include "neural_network.h"
#include "nn_gpu.h"
#include "papi_monitor.h"

int fast_module(int m, int n){
    if (m < n) {
        return m;
    } else {
        return m % n;
    }
}

int mod_test(int m, int n) {
    return m % n;
}

int fast_module2(int m, int n) {
    int resto = m;
    while (resto >= n) {
        resto -= n;
    }
    return resto;
}

int fast_module3(int m, int n) {
    if ((n & (n - 1)) == 0) {
        return m & (n - 1);
    }

    return m % n;
}

float RELU_derivative(float x){
    if (x>0) return 1;
    else return 0;
}


//Sigmoide
float Sigmoide(float x){
    return 1.0f/(1.0f+expf(-x));
}

float Sigmoide_derivative(float x){
    float s = Sigmoide(x);
    return s * (1.0f - s);
}
//Fin Sigmoide


float Tanh_derivative(float x){
    float t = tanhf(x);
    return 1.0f - t * t;
}


//SGD
void swap(int *a, int *b)
{
    int temp = *a;
    *a = *b;
    *b = temp;
}

void random_permutation(int *indices, int n)
{
    for (int i = 0; i < n; i++) {
        indices[i] = i;
    }

    for (int i = n - 1; i > 0; i--) {
        int j = rand() % (i + 1);
        swap(&indices[i], &indices[j]);
    }
}

//Fin SGD

int NN_init(NeuralNetwork* neuralnet,int num_layers){
    if (neuralnet == NULL){
        printf("No se inicializo la NN\n");
        return -1;
    }
    neuralnet->num_layers = num_layers;
    DenseLayer* Layer = (DenseLayer*)malloc(num_layers*sizeof(DenseLayer));
    if (Layer == NULL){
        printf("No se inicializo la NN\n");
        return -1;
    }
    for (int layer_indx = 0; layer_indx < num_layers; layer_indx++){
        Layer[layer_indx].initialized = 0;
    }
    neuralnet->layers = Layer;
    return 0;
}


int NN_gpu_init(
    NeuralNetworkGPU *gpu,
    const NeuralNetwork *cpu,
    int batch_capacity
) {

    if (gpu == NULL || cpu == NULL ||
        cpu->layers == NULL || cpu->num_layers <= 0 ||
        batch_capacity <= 0) {
        return -1;
    }

    memset(gpu, 0, sizeof(NeuralNetworkGPU));

    gpu->num_layers = cpu->num_layers;
    gpu->batch_capacity = batch_capacity;

    gpu->input_size = cpu->layers[0].input_size;

    gpu->output_size =
        cpu->layers[cpu->num_layers - 1].output_size;

    gpu->layers = (DenseLayerGPU *)
        calloc(gpu->num_layers, sizeof(DenseLayerGPU));

    if (gpu->layers == NULL) {
        return -1;
    }

    // Crear contexto cuBLAS
    cublasStatus_t status = cublasCreate(&gpu->handle);

    if (status != CUBLAS_STATUS_SUCCESS) {
        NN_gpu_free(gpu);
        return -1;
    }

    gpu->handle_created = 1;

    for (int l = 0; l < gpu->num_layers; l++) {

        const DenseLayer *host_layer = &cpu->layers[l];
        DenseLayerGPU *device_layer = &gpu->layers[l];

        if (!host_layer->initialized ||
            host_layer->input_size <= 0 ||
            host_layer->output_size <= 0 ||
            host_layer->weights == NULL ||
            host_layer->bias == NULL) {

            NN_gpu_free(gpu);
            return -1;
        }

        int in = host_layer->input_size;
        int out = host_layer->output_size;

        device_layer->input_size = in;
        device_layer->output_size = out;

        size_t weights_size =
            (size_t)in * out * sizeof(float);

        size_t bias_size =
            (size_t)out * sizeof(float);

        size_t activation_size =
            (size_t)out * batch_capacity * sizeof(float);

        // Pesos
        if (cudaMalloc(
            (void **)&device_layer->d_weights,
            weights_size) != cudaSuccess) {
            NN_gpu_free(gpu);
            return -1;
        }

        // Bias
        if (cudaMalloc(
            (void **)&device_layer->d_bias,
            bias_size) != cudaSuccess) {
            NN_gpu_free(gpu);
            return -1;
        }

        // Gradientes de pesos
        if (cudaMalloc(
            (void **)&device_layer->d_grad_weights,
            weights_size) != cudaSuccess) {
            NN_gpu_free(gpu);
            return -1;
        }

        // Gradientes de bias
        if (cudaMalloc(
            (void **)&device_layer->d_grad_bias,
            bias_size) != cudaSuccess) {
            NN_gpu_free(gpu);
            return -1;
        }

        // Activaciones
        if (cudaMalloc(
            (void **)&device_layer->d_a,
            activation_size) != cudaSuccess) {
            NN_gpu_free(gpu);
            return -1;
        }

        // Preactivaciones
        if (cudaMalloc(
            (void **)&device_layer->d_z,
            activation_size) != cudaSuccess) {
            NN_gpu_free(gpu);
            return -1;
        }

        // Gradiente de activaciones
        if (cudaMalloc(
            (void **)&device_layer->d_da,
            activation_size) != cudaSuccess) {
            NN_gpu_free(gpu);
            return -1;
        }

        // Gradiente de preactivaciones
        if (cudaMalloc(
            (void **)&device_layer->d_dz,
            activation_size) != cudaSuccess) {
            NN_gpu_free(gpu);
            return -1;
        }

        // Inicializar gradientes y buffers
        cudaMemset(device_layer->d_grad_weights, 0,
                   weights_size);

        cudaMemset(device_layer->d_grad_bias, 0,
                   bias_size);

        cudaMemset(device_layer->d_a, 0,
                   activation_size);

        cudaMemset(device_layer->d_z, 0,
                   activation_size);

        cudaMemset(device_layer->d_da, 0,
                   activation_size);

        cudaMemset(device_layer->d_dz, 0,
                   activation_size);
    }

    // Reservar acumulador de perdida
    if (cudaMalloc(
            (void **)&gpu->d_loss,
            sizeof(float)) != cudaSuccess)
    {
        NN_gpu_free(gpu);
        return -1;
    }

    cudaMemset(gpu->d_loss, 0, sizeof(float));

    gpu->initialized = 1;

    printf("Red neuronal inicializada en GPU.\n");

    return 0;
}


int NN_gpu_upload_weights(
    NeuralNetworkGPU *gpu,
    const NeuralNetwork *cpu
) {

    if (gpu == NULL || cpu == NULL ||
        !gpu->initialized ||
        cpu->num_layers != gpu->num_layers) {
        return -1;
    }

    for (int l = 0; l < gpu->num_layers; l++) {

        const DenseLayer *host_layer = &cpu->layers[l];
        DenseLayerGPU *device_layer = &gpu->layers[l];

        int in = host_layer->input_size;
        int out = host_layer->output_size;

        if (in != device_layer->input_size ||
            out != device_layer->output_size) {
            return -1;
        }

        size_t n_weights = (size_t)in * out;

        float *column_major_weights =
            (float *)malloc(n_weights * sizeof(float));

        if (column_major_weights == NULL) {
            return -1;
        }

        // Convertir row-major -> column-major
        for (int i = 0; i < out; i++) {

            for (int j = 0; j < in; j++) {

                column_major_weights[i + j * out] =
                    host_layer->weights[i * in + j];

            }
        }

        // Copiar pesos
        cudaError_t err = cudaMemcpy(
            device_layer->d_weights,
            column_major_weights,
            n_weights * sizeof(float),
            cudaMemcpyHostToDevice
        );

        free(column_major_weights);

        if (err != cudaSuccess) {
            printf("Error copiando pesos: %s\n",
                   cudaGetErrorString(err));
            return -1;
        }

        // Copiar bias
        err = cudaMemcpy(
            device_layer->d_bias,
            host_layer->bias,
            (size_t)out * sizeof(float),
            cudaMemcpyHostToDevice
        );

        if (err != cudaSuccess) {
            printf("Error copiando bias: %s\n",
                   cudaGetErrorString(err));
            return -1;
        }
    }

    printf("Pesos y bias transferidos a GPU.\n");

    return 0;
}


int NN_gpu_upload_dataset(
    NeuralNetworkGPU *gpu,
    const NeuralNetwork *cpu,
    const float *X,
    const float *Y,
    int n_examples
) {

    if (gpu == NULL || cpu == NULL ||
        !gpu->initialized ||
        X == NULL || Y == NULL ||
        n_examples <= 0) {
        return -1;
    }

    int input_size = gpu->input_size;
    int output_size = gpu->output_size;

    size_t nx = (size_t)input_size * n_examples;
    size_t ny = (size_t)output_size * n_examples;

    float *host_X = (float *)malloc(nx * sizeof(float));
    float *host_Y = (float *)malloc(ny * sizeof(float));

    if (host_X == NULL || host_Y == NULL) {
        free(host_X);
        free(host_Y);
        return -1;
    }

    // X: ejemplos por filas -> características por filas
    for (int e = 0; e < n_examples; e++) {

        for (int j = 0; j < input_size; j++) {

            host_X[j + (size_t)e * input_size] =
                X[(size_t)e * input_size + j];

        }
    }

    // Y: ejemplos por filas -> salidas por filas
    for (int e = 0; e < n_examples; e++) {

        for (int j = 0; j < output_size; j++) {

            host_Y[j + (size_t)e * output_size] =
                Y[(size_t)e * output_size + j];

        }
    }

    float *new_d_X = NULL;
    float *new_d_Y = NULL;

    cudaError_t err = cudaMalloc(
        (void **)&new_d_X,
        nx * sizeof(float)
    );

    if (err != cudaSuccess) {
        goto error;
    }

    err = cudaMalloc(
        (void **)&new_d_Y,
        ny * sizeof(float)
    );

    if (err != cudaSuccess) {
        goto error;
    }

    err = cudaMemcpy(
        new_d_X,
        host_X,
        nx * sizeof(float),
        cudaMemcpyHostToDevice
    );

    if (err != cudaSuccess) {
        goto error;
    }

    err = cudaMemcpy(
        new_d_Y,
        host_Y,
        ny * sizeof(float),
        cudaMemcpyHostToDevice
    );

    if (err != cudaSuccess) {
        goto error;
    }

    // Reemplazar dataset anterior, si existe
    if (gpu->d_X != NULL)
        cudaFree(gpu->d_X);

    if (gpu->d_Y != NULL)
        cudaFree(gpu->d_Y);

    gpu->d_X = new_d_X;
    gpu->d_Y = new_d_Y;
    gpu->n_examples = n_examples;

    free(host_X);
    free(host_Y);

    printf("Dataset transferido a GPU.\n");

    return 0;

error:

    printf("Error transfiriendo dataset: %s\n",
           cudaGetErrorString(err));

    if (new_d_X != NULL)
        cudaFree(new_d_X);

    if (new_d_Y != NULL)
        cudaFree(new_d_Y);

    free(host_X);
    free(host_Y);

    return -1;
}


void NN_gpu_free(NeuralNetworkGPU *gpu) {

    if (gpu == NULL)
        return;

    if (gpu->layers != NULL) {

        for (int l = 0; l < gpu->num_layers; l++) {

            DenseLayerGPU *L = &gpu->layers[l];

            if (L->d_weights)
                cudaFree(L->d_weights);

            if (L->d_bias)
                cudaFree(L->d_bias);

            if (L->d_grad_weights)
                cudaFree(L->d_grad_weights);

            if (L->d_grad_bias)
                cudaFree(L->d_grad_bias);

            if (L->d_a)
                cudaFree(L->d_a);

            if (L->d_z)
                cudaFree(L->d_z);

            if (L->d_da)
                cudaFree(L->d_da);

            if (L->d_dz)
                cudaFree(L->d_dz);
        }

        free(gpu->layers);
    }

    if (gpu->d_X)
        cudaFree(gpu->d_X);

    if (gpu->d_Y)
        cudaFree(gpu->d_Y);
    
    if (gpu->d_loss)
        cudaFree(gpu->d_loss);

    if (gpu->handle_created)
        cublasDestroy(gpu->handle);

    memset(gpu, 0, sizeof(NeuralNetworkGPU));

    printf("Memoria GPU liberada.\n");
}



int NN_Layer_innit(NeuralNetwork* neuralnet, int layer_indx, int input_size,int output_size, int actfunction){
    if (layer_indx>neuralnet->num_layers-1){
        printf("El indice de layer  %d es mayor que la capacidad inicializada de la nn\n",layer_indx);
        return -1;
    }
    if (layer_indx !=0 && input_size != neuralnet->layers[layer_indx-1].output_size){
        printf("El tamaño del output anterior no es igual a el input de esta capa \n");
        return -1;
    }
    if (neuralnet->layers[layer_indx].initialized!=0){
        printf("%d ",layer_indx);
        printf("Esta capa ya esta inicializada compadre \n");
        return -1;
    }
    DenseLayer* Layer = &(neuralnet->layers[layer_indx]);
    Layer->input_size = input_size;
    Layer->output_size = output_size;
    Layer->bias    = (float*)malloc(output_size*sizeof(float));
    Layer->grad_weights = (float*)malloc((size_t)input_size*output_size*sizeof(float));
    Layer->grad_bias    = (float*)malloc(output_size*sizeof(float));
    Layer->weights = (float*)malloc((size_t)input_size*output_size*sizeof(float));

    float ab = 0;
    if (actfunction == 1){
        ab = sqrtf(6/(float)input_size);
    }
    if (actfunction == 2 || actfunction == 3){
        ab = sqrtf(6/(float)(input_size + output_size));
    }

    for (int i = 0; i < output_size; i++){
        for (int j = 0; j < input_size; j++){
            float rnd = (float)drand48();
            Layer->weights[i*input_size+j] = 2*ab*rnd - ab; //random entre (-ab,ab)
        }
        Layer->bias[i] = 0.0f;
    }

    neuralnet->layers[layer_indx].initialized=1;
    return 0;
}

float activation_host(float x, int actfunction)
{
    if (actfunction == 1)
        return fmaxf(0.0f, x);

    if (actfunction == 2)
        return 1.0f / (1.0f + expf(-x));

    return tanhf(x);
}


int NN_forward_cpu_reference(
    const NeuralNetwork *nn,
    const float *x,
    int actfunction,
    float *output
)
{
    if (!nn || !x || !output)
        return -1;

    int L = nn->num_layers;

    float *current = (float *)malloc(
        nn->layers[0].input_size * sizeof(float)
    );

    if (!current)
        return -1;

    memcpy(
        current,
        x,
        nn->layers[0].input_size * sizeof(float)
    );

    for (int l = 0; l < L; l++)
    {
        const DenseLayer *layer = &nn->layers[l];

        float *next = (float *)malloc(
            layer->output_size * sizeof(float)
        );

        if (!next)
        {
            free(current);
            return -1;
        }

        for (int i = 0; i < layer->output_size; i++)
        {
            float z = layer->bias[i];

            for (int j = 0; j < layer->input_size; j++)
            {
                z += layer->weights[
                    i * layer->input_size + j
                ] * current[j];
            }

            // Última capa lineal
            if (l == L - 1)
                next[i] = z;
            else
                next[i] = activation_host(z, actfunction);
        }

        free(current);
        current = next;
    }

    memcpy(
        output,
        current,
        nn->layers[L - 1].output_size * sizeof(float)
    );

    free(current);

    return 0;
}

int NN_backward_cpu_reference(
    NeuralNetwork *nn,
    const float *X,
    const float *Y,
    int batch_start,
    int batch_size,
    int actfunction
)
{
    if (nn == NULL || X == NULL || Y == NULL ||
        batch_start < 0 || batch_size <= 0 ||
        nn->num_layers <= 0)
    {
        return -1;
    }

    int L = nn->num_layers;
    int last = L - 1;
    int input_size = nn->layers[0].input_size;
    int final_size = nn->layers[last].output_size;

    // Buffers temporales para un ejemplo.
    float **a  = (float **)calloc(L, sizeof(float *));
    float **z  = (float **)calloc(L, sizeof(float *));
    float **da = (float **)calloc(L, sizeof(float *));
    float **dz = (float **)calloc(L, sizeof(float *));

    if (!a || !z || !da || !dz)
        goto error;

    for (int l = 0; l < L; l++)
    {
        int out = nn->layers[l].output_size;

        a[l]  = (float *)malloc(out * sizeof(float));
        z[l]  = (float *)malloc(out * sizeof(float));
        da[l] = (float *)malloc(out * sizeof(float));
        dz[l] = (float *)malloc(out * sizeof(float));

        if (!a[l] || !z[l] || !da[l] || !dz[l])
            goto error;

        // Inicializar gradientes CPU.
        memset(
            nn->layers[l].grad_weights,
            0,
            (size_t)nn->layers[l].input_size *
            out * sizeof(float)
        );

        memset(
            nn->layers[l].grad_bias,
            0,
            out * sizeof(float)
        );
    }

    // Procesar exactamente el mismo minibatch que la GPU.
    for (int b = 0; b < batch_size; b++)
    {
        const float *x =
            X + (size_t)(batch_start + b) * input_size;

        const float *y =
            Y + (size_t)(batch_start + b) * final_size;

        // =================================
        // FORWARD CPU
        // =================================

        for (int l = 0; l < L; l++)
        {
            DenseLayer *layer = &nn->layers[l];

            const float *previous =
                (l == 0) ? x : a[l - 1];

            for (int i = 0; i < layer->output_size; i++)
            {
                float sum = layer->bias[i];

                for (int j = 0; j < layer->input_size; j++)
                {
                    sum += layer->weights[
                        i * layer->input_size + j
                    ] * previous[j];
                }

                z[l][i] = sum;

                if (l == last)
                    a[l][i] = sum;
                else
                    a[l][i] = activation_host(sum, actfunction);
            }
        }

        // =================================
        // GRADIENTE DE LA SALIDA
        // =================================

        for (int i = 0; i < final_size; i++)
        {
            da[last][i] = a[last][i] - y[i];
        }

        // =================================
        // BACKPROPAGATION CPU
        // =================================

        for (int l = last; l >= 0; l--)
        {
            DenseLayer *layer = &nn->layers[l];

            const float *previous =
                (l == 0) ? x : a[l - 1];

            for (int i = 0; i < layer->output_size; i++)
            {
                float derivative = 1.0f;

                if (l != last)
                {
                    if (actfunction == 1)
                        derivative = RELU_derivative(z[l][i]);

                    else if (actfunction == 2)
                        derivative = Sigmoide_derivative(z[l][i]);

                    else
                        derivative = Tanh_derivative(z[l][i]);
                }

                dz[l][i] = da[l][i] * derivative;

                // Gradiente del bias.
                nn->layers[l].grad_bias[i] += dz[l][i];

                // Gradiente de los pesos.
                for (int j = 0; j < layer->input_size; j++)
                {
                    nn->layers[l].grad_weights[
                        i * layer->input_size + j
                    ] += dz[l][i] * previous[j];
                }
            }

            // Propagar gradiente a la capa anterior.
            if (l > 0)
            {
                for (int j = 0; j < layer->input_size; j++)
                {
                    float sum = 0.0f;

                    for (int i = 0; i < layer->output_size; i++)
                    {
                        sum += dz[l][i] *
                            layer->weights[
                                i * layer->input_size + j
                            ];
                    }

                    da[l - 1][j] = sum;
                }
            }
        }
    }

    // =================================
    // PROMEDIAR GRADIENTES
    // =================================

    for (int l = 0; l < L; l++)
    {
        DenseLayer *layer = &nn->layers[l];

        int in = layer->input_size;
        int out = layer->output_size;

        for (int i = 0; i < out; i++)
        {
            layer->grad_bias[i] /= batch_size;

            for (int j = 0; j < in; j++)
            {
                layer->grad_weights[
                    i * in + j
                ] /= batch_size;
            }
        }
    }

    // Liberar buffers temporales.
    for (int l = 0; l < L; l++)
    {
        free(a[l]);
        free(z[l]);
        free(da[l]);
        free(dz[l]);
    }

    free(a);
    free(z);
    free(da);
    free(dz);

    return 0;

error:

    if (a && z && da && dz)
    {
        for (int l = 0; l < L; l++)
        {
            free(a[l]);
            free(z[l]);
            free(da[l]);
            free(dz[l]);
        }
    }

    free(a);
    free(z);
    free(da);
    free(dz);

    return -1;
}

int NN_validate_sgd_update(
    NeuralNetwork *cpu,
    NeuralNetworkGPU *gpu,
    float learning_rate)
{
    if (cpu == NULL || gpu == NULL ||
        !gpu->initialized || learning_rate <= 0.0f)
    {
        return -1;
    }

    // 1. Actualizar parametros en GPU.
    if (NN_gpu_update(gpu, learning_rate) != 0)
    {
        printf("Error ejecutando actualizacion SGD en GPU.\n");
        return -1;
    }

    // 2. Actualizar parametros de referencia en CPU.
    for (int l = 0; l < cpu->num_layers; l++)
    {
        DenseLayer *layer = &cpu->layers[l];

        for (int i = 0; i < layer->output_size; i++)
        {
            layer->bias[i] -=
                learning_rate * layer->grad_bias[i];

            for (int j = 0; j < layer->input_size; j++)
            {
                size_t idx =
                    (size_t)i * layer->input_size + j;

                layer->weights[idx] -=
                    learning_rate * layer->grad_weights[idx];
            }
        }
    }

    // 3. Comparar parametros CPU vs GPU.
    float max_error = 0.0f;
    double total_error = 0.0;
    size_t total_values = 0;

    for (int l = 0; l < cpu->num_layers; l++)
    {
        DenseLayer *cpu_layer = &cpu->layers[l];
        DenseLayerGPU *gpu_layer = &gpu->layers[l];

        int in = cpu_layer->input_size;
        int out = cpu_layer->output_size;

        size_t weight_count = (size_t)in * out;

        float *gpu_weights =
            (float *)malloc(weight_count * sizeof(float));

        float *gpu_bias =
            (float *)malloc((size_t)out * sizeof(float));

        if (!gpu_weights || !gpu_bias)
        {
            printf("Error reservando memoria para validar SGD.\n");

            free(gpu_weights);
            free(gpu_bias);

            return -1;
        }

        cudaError_t err = cudaMemcpy(
            gpu_weights,
            gpu_layer->d_weights,
            weight_count * sizeof(float),
            cudaMemcpyDeviceToHost
        );

        if (err != cudaSuccess)
        {
            printf("Error copiando pesos GPU: %s\n",
                   cudaGetErrorString(err));

            free(gpu_weights);
            free(gpu_bias);

            return -1;
        }

        err = cudaMemcpy(
            gpu_bias,
            gpu_layer->d_bias,
            (size_t)out * sizeof(float),
            cudaMemcpyDeviceToHost
        );

        if (err != cudaSuccess)
        {
            printf("Error copiando bias GPU: %s\n",
                   cudaGetErrorString(err));

            free(gpu_weights);
            free(gpu_bias);

            return -1;
        }

        float layer_max_error = 0.0f;

        // Comparar pesos.
        for (int i = 0; i < out; i++)
        {
            for (int j = 0; j < in; j++)
            {
                // CPU: row-major.
                size_t cpu_idx = (size_t)i * in + j;

                // GPU: column-major.
                size_t gpu_idx = (size_t)i + (size_t)j * out;

                float error = fabsf(
                    cpu_layer->weights[cpu_idx] -
                    gpu_weights[gpu_idx]
                );

                if (error > layer_max_error)
                    layer_max_error = error;

                if (error > max_error)
                    max_error = error;

                total_error += error;
                total_values++;
            }
        }

        // Comparar bias.
        for (int i = 0; i < out; i++)
        {
            float error = fabsf(
                cpu_layer->bias[i] - gpu_bias[i]
            );

            if (error > layer_max_error)
                layer_max_error = error;

            if (error > max_error)
                max_error = error;

            total_error += error;
            total_values++;
        }

        printf(
            "Capa %d | Error maximo de parametros: %e\n",
            l,
            layer_max_error
        );

        free(gpu_weights);
        free(gpu_bias);
    }

    double mean_error = total_error / total_values;

    printf("\n========== RESULTADOS SGD ==========\n");
    printf("Error maximo global: %e\n", max_error);
    printf("Error promedio global: %e\n", mean_error);

    if (max_error < 1e-5f)
    {
        printf("\nVALIDACION EXITOSA: actualizacion SGD CPU y GPU coinciden.\n");
        return 0;
    }

    printf("\nVALIDACION FALLIDA: actualizacion SGD no coincide.\n");
    return -1;
}

double NN_gpu_evaluate_loss(
    NeuralNetworkGPU *gpu,
    int n_examples,
    int batch_size,
    int actfunction)
{
    double total_loss = 0.0;

    for (int start = 0; start < n_examples; start += batch_size)
    {
        int current_batch = n_examples - start;

        if (current_batch > batch_size)
            current_batch = batch_size;

        // Forward
        if (NN_gpu_forward(
                gpu,
                start,
                current_batch,
                actfunction) != 0)
        {
            return -1.0;
        }

        // Perdida del minibatch
        float batch_loss = 0.0f;

        if (NN_gpu_batch_loss(
                gpu,
                start,
                current_batch,
                &batch_loss) != 0)
        {
            return -1.0;
        }

        total_loss += batch_loss;
    }

    return total_loss / n_examples;
}


// =============================================
// MEDICION PAPI: FUNCIONES CPU
// =============================================

typedef float (*UnaryFunction)(float);


// Medir funciones que reciben un float
static void benchmark_unary(
    PAPIMonitor *monitor,
    const char *name,
    UnaryFunction function,
    const float *inputs,
    int iterations
)
{
    volatile float result = 0.0f;

    if (papi_monitor_start(monitor) != 0)
        return;

    for (int i = 0; i < iterations; i++)
    {
        result += function(inputs[i]);
    }

    papi_monitor_stop(monitor, name);

    printf("Resultado de control: %.6f\n", (float)result);

    printf("Promedio por llamada:\n");

    for (int i = 0; i < NUM_PAPI_EVENTS; i++)
    {
        printf("  %s: %.2f\n",
               papi_event_names[i],
               (double)monitor->values[i] / iterations);
    }
}


// Medir activation_host()
static void benchmark_activation_host(
    PAPIMonitor *monitor,
    const float *inputs,
    int iterations,
    int actfunction
)
{
    volatile float result = 0.0f;

    if (papi_monitor_start(monitor) != 0)
        return;

    for (int i = 0; i < iterations; i++)
    {
        result += activation_host(inputs[i], actfunction);
    }

    char name[80];

    snprintf(name, sizeof(name),
             "activation_host - Funcion %d",
             actfunction);

    papi_monitor_stop(monitor, name);

    printf("Resultado de control: %.6f\n", (float)result);

    for (int i = 0; i < NUM_PAPI_EVENTS; i++)
    {
        printf("  Promedio %s: %.2f\n",
               papi_event_names[i],
               (double)monitor->values[i] / iterations);
    }
}


int main()
{

    printf("\n========== MAIN GPU EJECUTANDO ==========\n");

    // =====================================
    // CONFIGURACION DE LA RED NEURONAL
    // =====================================

    double start_total = omp_get_wtime();

    NeuralNetwork *neuralnet =
        (NeuralNetwork *)malloc(sizeof(NeuralNetwork));

    if (!neuralnet)
    {
        printf("Error reservando memoria para la red.\n");
        return -1;
    }

    
    // =====================================
    // INICIALIZACION PAPI
    // =====================================

    int papi_version = PAPI_library_init(PAPI_VER_CURRENT);

    if (papi_version != PAPI_VER_CURRENT)
    {
        printf("Error inicializando PAPI.\n");
        free(neuralnet);
        return -1;
    }

    PAPIMonitor papi;

    if (papi_monitor_init(&papi) != 0)
    {
        printf("Error creando monitor PAPI.\n");
        PAPI_shutdown();
        free(neuralnet);
        return -1;
    }


    // =====================================
    // INICIALIZACION CPU
    // =====================================

    srand(420);
    srand48(420);

    papi_monitor_start(&papi);

    int init_status = NN_init(neuralnet, 4);

    papi_monitor_stop(&papi, "NN_init");

    if (init_status != 0)
    {
        papi_monitor_destroy(&papi);
        PAPI_shutdown();
        free(neuralnet);
        return -1;
    }


    int input_size = 1;
    int n_examples = 1 << 20;
    int n_epochs = 16;
    int batch_size = 1024;

    float learning_rate = 0.01f;

    int out_size = 1;

    // =====================================
    // GENERACION DEL DATASET
    // =====================================

    float *X = (float *)malloc(
        (size_t)input_size * n_examples * sizeof(float)
    );

    float *Y = (float *)malloc(
        (size_t)out_size * n_examples * sizeof(float)
    );

    if (!X || !Y)
    {
        printf("Error reservando memoria del dataset.\n");

        free(X);
        free(Y);
        free(neuralnet);

        return -1;
    }

    for (int i = 0; i < n_examples; i++)
    {
        X[i] = drand48();
        Y[i] = 2.0f * X[i] * X[i] + 1.0f;
    }

    // =====================================
    // SELECCION DE ACTIVACION
    // =====================================

    printf("Decida la funcion de activacion:\n");
    printf("1) ReLU\n");
    printf("2) Sigmoide\n");
    printf("3) Tanh\n");

    int actfunction;

    if (scanf("%d", &actfunction) != 1 ||
        actfunction < 1 || actfunction > 3)
    {
        printf("Funcion de activacion invalida.\n");

        free(X);
        free(Y);
        free(neuralnet->layers);
        free(neuralnet);

        return -1;
    }

    // =====================================
    // INICIALIZACION DE CAPAS
    // =====================================

    
    // =====================================
    // MEDICION DE INICIALIZACION DE CAPAS
    // =====================================

    papi_monitor_start(&papi);

    int layer_status = NN_Layer_innit(
        neuralnet, 0, input_size, 64, actfunction
    );

    papi_monitor_stop(&papi, "NN_Layer_innit - Capa 0");

    if (layer_status != 0)
        return -1;


    papi_monitor_start(&papi);

    layer_status = NN_Layer_innit(
        neuralnet, 1, 64, 64, actfunction
    );

    papi_monitor_stop(&papi, "NN_Layer_innit - Capa 1");

    if (layer_status != 0)
        return -1;


    papi_monitor_start(&papi);

    layer_status = NN_Layer_innit(
        neuralnet, 2, 64, 64, actfunction
    );

    papi_monitor_stop(&papi, "NN_Layer_innit - Capa 2");

    if (layer_status != 0)
        return -1;


    papi_monitor_start(&papi);

    layer_status = NN_Layer_innit(
        neuralnet, 3, 64, out_size, actfunction
    );

    papi_monitor_stop(&papi, "NN_Layer_innit - Capa 3");

    if (layer_status != 0)
        return -1;

    
// =============================================
// ETAPA 2: BENCHMARK DE FUNCIONES CPU
// =============================================

printf("\n========================================\n");
printf("MEDICION PAPI - FUNCIONES CPU\n");
printf("========================================\n");

const int activation_iterations = 1000000;

// Crear datos de prueba fuera de la medicion
float *activation_inputs = (float *)malloc(
    activation_iterations * sizeof(float)
);

if (activation_inputs == NULL)
{
    printf("Error reservando datos de prueba.\n");
    return -1;
}

for (int i = 0; i < activation_iterations; i++)
{
    activation_inputs[i] =
        ((i % 2001) - 1000) / 1000.0f;
}


// ---------------------------------------------
// 1. FUNCIONES DE ACTIVACION Y DERIVADAS
// ---------------------------------------------

benchmark_unary(
    &papi,
    "RELU_derivative",
    RELU_derivative,
    activation_inputs,
    activation_iterations
);

benchmark_unary(
    &papi,
    "Sigmoide",
    Sigmoide,
    activation_inputs,
    activation_iterations
);

benchmark_unary(
    &papi,
    "Sigmoide_derivative",
    Sigmoide_derivative,
    activation_inputs,
    activation_iterations
);

benchmark_unary(
    &papi,
    "Tanh_derivative",
    Tanh_derivative,
    activation_inputs,
    activation_iterations
);


// ---------------------------------------------
// 2. ACTIVATION_HOST
// ---------------------------------------------

benchmark_activation_host(
    &papi,
    activation_inputs,
    activation_iterations,
    1
);

benchmark_activation_host(
    &papi,
    activation_inputs,
    activation_iterations,
    2
);

benchmark_activation_host(
    &papi,
    activation_inputs,
    activation_iterations,
    3
);


// ---------------------------------------------
// 3. RANDOM_PERMUTATION
// ---------------------------------------------

int *indices = (int *)malloc(
    (size_t)n_examples * sizeof(int)
);

if (indices == NULL)
{
    free(activation_inputs);
    return -1;
}

papi_monitor_start(&papi);

random_permutation(indices, n_examples);

papi_monitor_stop(&papi, "random_permutation");

free(indices);


// ---------------------------------------------
// 4. FORWARD CPU REFERENCE
// ---------------------------------------------

float *cpu_output = (float *)malloc(
    (size_t)out_size * sizeof(float)
);

if (cpu_output == NULL)
{
    free(activation_inputs);
    return -1;
}

const int forward_iterations = 1000;

papi_monitor_start(&papi);

for (int i = 0; i < forward_iterations; i++)
{
    NN_forward_cpu_reference(
        neuralnet,
        X,
        actfunction,
        cpu_output
    );
}

papi_monitor_stop(
    &papi,
    "NN_forward_cpu_reference"
);

printf("Promedio por llamada: %.2f ciclos CPU\n",
       (double)papi.values[0] / forward_iterations);

printf("Prediccion de control: %.6f\n", cpu_output[0]);

free(cpu_output);


// ---------------------------------------------
// 5. BACKWARD CPU REFERENCE
// ---------------------------------------------

const int backward_iterations = 5;

papi_monitor_start(&papi);

for (int i = 0; i < backward_iterations; i++)
{
    NN_backward_cpu_reference(
        neuralnet,
        X,
        Y,
        0,
        batch_size,
        actfunction
    );
}

papi_monitor_stop(
    &papi,
    "NN_backward_cpu_reference"
);

printf("Promedio por llamada: %.2f ciclos CPU\n",
       (double)papi.values[0] / backward_iterations);


// ---------------------------------------------
// LIBERAR DATOS DE PRUEBA
// ---------------------------------------------

free(activation_inputs);

printf("\nBenchmark CPU finalizado.\n");

printf("========================================\n\n");


    // =====================================
    // ETAPA 1: INICIALIZACION GPU
    // =====================================

    NeuralNetworkGPU gpu_nn;

    if (NN_gpu_init(&gpu_nn, neuralnet, batch_size) != 0)
    {
        printf("Error inicializando GPU.\n");

        free(X);
        free(Y);
        free(neuralnet->layers);
        free(neuralnet);

        return -1;
    }

    printf("\nEtapa 1: Inicializacion GPU completada.\n");

    // =====================================
    // TRANSFERENCIA DE PESOS Y BIAS
    // =====================================

    if (NN_gpu_upload_weights(&gpu_nn, neuralnet) != 0)
    {
        printf("Error transfiriendo parametros a GPU.\n");

        NN_gpu_free(&gpu_nn);
        free(X);
        free(Y);
        free(neuralnet->layers);
        free(neuralnet);

        return -1;
    }

    // =====================================
    // TRANSFERENCIA DEL DATASET
    // =====================================

    if (NN_gpu_upload_dataset(
            &gpu_nn,
            neuralnet,
            X,
            Y,
            n_examples) != 0)
    {
        printf("Error transfiriendo dataset a GPU.\n");

        NN_gpu_free(&gpu_nn);
        free(X);
        free(Y);
        free(neuralnet->layers);
        free(neuralnet);

        return -1;
    }

    printf("Dataset y parametros transferidos correctamente.\n");

    // =====================================
    // ETAPA 5: ENTRENAMIENTO GPU
    // =====================================

    printf("\n========================================\n");
    printf("INICIANDO ENTRENAMIENTO EN GPU\n");
    printf("========================================\n");

    printf("Ejemplos: %d\n", n_examples);
    printf("Epochs: %d\n", n_epochs);
    printf("Batch size: %d\n", batch_size);
    printf("Learning rate: %f\n", learning_rate);

    int batches_per_epoch =
        (n_examples + batch_size - 1) / batch_size;

    printf("Minibatches por epoch: %d\n", batches_per_epoch);

    // =====================================
    // PERDIDA INICIAL
    // =====================================

    double initial_loss = NN_gpu_evaluate_loss(
        &gpu_nn,
        n_examples,
        batch_size,
        actfunction
    );

    if (initial_loss < 0.0 || !isfinite(initial_loss))
    {
        printf("Error evaluando perdida inicial.\n");

        NN_gpu_free(&gpu_nn);
        free(X);
        free(Y);
        free(neuralnet->layers);
        free(neuralnet);

        return -1;
    }

    printf("\nPerdida inicial: %.9f\n", initial_loss);

    // =====================================
    // CICLO DE ENTRENAMIENTO
    // =====================================

    double training_time = 0.0;

    for (int epoch = 0; epoch < n_epochs; epoch++)
    {
        printf("\nEpoch %d/%d\n", epoch + 1, n_epochs);

        cudaDeviceSynchronize();

        double start_epoch = omp_get_wtime();

        // Recorrer todos los minibatches
        for (int start = 0; start < n_examples; start += batch_size)
        {
            int current_batch = n_examples - start;

            if (current_batch > batch_size)
                current_batch = batch_size;

            // 1. FORWARD PROPAGATION
            if (NN_gpu_forward(
                    &gpu_nn,
                    start,
                    current_batch,
                    actfunction) != 0)
            {
                printf("Error en Forward, epoch %d, batch %d.\n",
                    epoch + 1, start);

                NN_gpu_free(&gpu_nn);
                free(X);
                free(Y);
                free(neuralnet->layers);
                free(neuralnet);

                return -1;
            }

            // 2. BACKPROPAGATION
            if (NN_backward_gpu(
                    &gpu_nn,
                    start,
                    current_batch,
                    actfunction) != 0)
            {
                printf("Error en Backpropagation, epoch %d, batch %d.\n",
                    epoch + 1, start);

                NN_gpu_free(&gpu_nn);
                free(X);
                free(Y);
                free(neuralnet->layers);
                free(neuralnet);

                return -1;
            }

            // 3. ACTUALIZACION SGD
            if (NN_gpu_update(
                    &gpu_nn,
                    learning_rate) != 0)
            {
                printf("Error en actualizacion SGD.\n");

                NN_gpu_free(&gpu_nn);
                free(X);
                free(Y);
                free(neuralnet->layers);
                free(neuralnet);

                return -1;
            }
        }

        cudaDeviceSynchronize();

        double end_epoch = omp_get_wtime();

        training_time += end_epoch - start_epoch;

        printf("\n====================================\n");
        printf("RESULTADOS DE RENDIMIENTO GPU\n");
        printf("====================================\n");

        printf("Tiempo entrenamiento GPU: %.6f segundos\n",
            training_time);

        printf("Tiempo promedio por epoca: %.6f segundos\n",
            training_time / n_epochs);

    // =================================
    // EVALUAR PERDIDA DESPUES DEL EPOCH
    // =================================

    double epoch_loss = NN_gpu_evaluate_loss(
        &gpu_nn,
        n_examples,
        batch_size,
        actfunction
    );

    if (epoch_loss < 0.0 || !isfinite(epoch_loss))
    {
        printf("Error evaluando perdida del epoch.\n");

        NN_gpu_free(&gpu_nn);
        free(X);
        free(Y);
        free(neuralnet->layers);
        free(neuralnet);

        return -1;
    }

    printf("Epoch %d, Loss: %.9f\n",
           epoch + 1,
           epoch_loss);
}

// =====================================
// RESULTADO FINAL
// =====================================

double final_loss = NN_gpu_evaluate_loss(
    &gpu_nn,
    n_examples,
    batch_size,
    actfunction
);

double end_total = omp_get_wtime();

printf("\n========================================\n");
printf("ENTRENAMIENTO FINALIZADO\n");
printf("========================================\n");

printf("Perdida inicial: %.9f\n", initial_loss);
printf("Perdida final:   %.9f\n", final_loss);

if (final_loss < initial_loss)
{
    printf("\nLa perdida disminuyo. La red aprendio durante el entrenamiento.\n");
}
else
{
    printf("\nLa perdida no disminuyo. Revisar hiperparametros.\n");
}

// =====================================
// COMPROBAR PREDICCIONES
// =====================================

printf("\nPRIMERAS PREDICCIONES:\n");

if (NN_gpu_forward(
        &gpu_nn,
        0,
        batch_size,
        actfunction) == 0)
{
    DenseLayerGPU *last =
        &gpu_nn.layers[gpu_nn.num_layers - 1];

    float predictions[5];

    cudaError_t err = cudaMemcpy(
        predictions,
        last->d_a,
        5 * sizeof(float),
        cudaMemcpyDeviceToHost
    );

    if (err == cudaSuccess)
    {
        for (int i = 0; i < 5; i++)
        {
            printf(
                "X: %.5f | Real: %.5f | Prediccion: %.5f\n",
                X[i],
                Y[i],
                predictions[i]
            );
        }
    }
}

    // =====================================
    // LIBERAR MEMORIA
    // =====================================

    NN_gpu_free(&gpu_nn);

    free(X);
    free(Y);

    free(neuralnet->layers);
    free(neuralnet);

    // Liberar recursos PAPI
    papi_monitor_destroy(&papi);
    PAPI_shutdown();


    printf("\n====================================\n");
    printf("TIEMPO TOTAL DE EJECUCION: %.6f segundos\n",
           end_total - start_total);
    printf("====================================\n");

    return 0;
}