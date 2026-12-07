#ifndef NEURAL_NETWORK_H
#define NEURAL_NETWORK_H

typedef struct {
    int input_size;
    int output_size;

    float *weights;
    float *bias;

    float *grad_weights;
    float *grad_bias;

    int initialized;

} DenseLayer;

typedef struct {
    int num_layers;
    DenseLayer *layers;
} NeuralNetwork;

#endif