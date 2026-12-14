#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include <pthread.h>
#include <omp.h>
#include <cblas.h>
#include <papi.h>

%gcc -O2 -fopenmp nn_openblas.c -o nn -I$MKLROOT/include -I$PAPI_HOME/include -L$MKLROOT/lib/intel64 -L$PAPI_HOME/lib -Wl,-rpath,$MKLROOT/lib/intel64 -Wl,-rpath,$PAPI_HOME/lib -lmkl_intel_lp64 -lmkl_sequential -lmkl_core -lpapi -lpthread -lm -ldl
%printf "1\n1\n" | ./nn

#define MAXT  128
#define NSEC  7
#define NEV   3

static const char *zone_name[NSEC] = {
    "0 copia+memset",
    "1 fwd bias+sgemm",
    "2 fwd activacion",
    "3 bwd dz/gb",
    "4 bwd sgemm",
    "5 reduccion",
    "6 secuencial"
};

/* Eventos: revisar con `papi_avail -a` cuáles existen en tu CPU */
static int events[NEV] = { PAPI_TOT_CYC, PAPI_TOT_INS, PAPI_L2_DCM };

/* Una fila por hilo, con padding para evitar false sharing */
typedef struct {
    long long v[NSEC][NEV];
    char pad[64];
} AccRow;

static AccRow acc[MAXT];

static int       es_arr[MAXT];        /* eventset de cada hilo   */
static pthread_t tid_arr[MAXT];       /* hilo del SO de cada t   */
static volatile int thread_mismatch = 0;

/* Tiempos de espera por hilo (segundos), separados por padding */
static double t_wait_bar[MAXT * 8];   /* barrera A: antes de la reducción (desbalance de cómputo) */
static double t_in_red[MAXT * 8];     /* tiempo dentro de la reducción */
static double t_wait_red[MAXT * 8];   /* barrera B: tras la reducción (desbalance de la reducción) */
static double t_wait_seq[MAXT * 8];   /* barrera C: espera a que el hilo 0 actualice los pesos */

static inline void zone_begin(int es)
{
    PAPI_reset(es);
}

static inline void zone_end(int es, int t, int sec)
{
    long long v[NEV];
    if (PAPI_read(es, v) == PAPI_OK) {
        for (int e = 0; e < NEV; e++)
            acc[t].v[sec][e] += v[e];
    }
}

static void papi_setup_threads(int nthreads)
{
    int failed = 0;
    #pragma omp parallel num_threads(nthreads)
    {
        int t = omp_get_thread_num();
        int es = PAPI_NULL;
        int ok = 1;

        int r;
        if (t != 0) {
            r = PAPI_register_thread();
            if (r != PAPI_OK) {
                fprintf(stderr, "[hilo %d] PAPI_register_thread: %s\n", t, PAPI_strerror(r));
                ok = 0;
            }
        }
        tid_arr[t] = pthread_self();

        if (ok && (r = PAPI_create_eventset(&es)) != PAPI_OK) {
            fprintf(stderr, "[hilo %d] PAPI_create_eventset: %s\n", t, PAPI_strerror(r));
            ok = 0;
        }
        for (int e = 0; ok && e < NEV; e++) {
            r = PAPI_add_event(es, events[e]);
            if (r != PAPI_OK) {
                char nm[PAPI_MAX_STR_LEN];
                if (PAPI_event_code_to_name(events[e], nm) != PAPI_OK) strcpy(nm, "?");
                fprintf(stderr, "[hilo %d] PAPI_add_event(%s): %s\n", t, nm, PAPI_strerror(r));
                ok = 0;
            }
        }
        if (ok && (r = PAPI_start(es)) != PAPI_OK) {
            fprintf(stderr, "[hilo %d] PAPI_start: %s\n", t, PAPI_strerror(r));
            ok = 0;
        }

        es_arr[t] = es;
        if (!ok) {
            #pragma omp atomic write
            failed = 1;
        }
    }
    if (failed) {
        fprintf(stderr, "Error al crear/iniciar los eventsets de PAPI. "
                        "Revisa `papi_avail -a` y los eventos elegidos.\n");
        exit(1);
    }
}

static void papi_teardown_threads(int nthreads)
{
    #pragma omp parallel num_threads(nthreads)
    {
        int t = omp_get_thread_num();
        long long dummy[NEV];
        PAPI_stop(es_arr[t], dummy);
        PAPI_cleanup_eventset(es_arr[t]);
        PAPI_destroy_eventset(&es_arr[t]);
        if (t != 0) PAPI_unregister_thread();
    }
}

static void papi_report(int nthreads)
{
    long long tot[NSEC][NEV];
    long long cyc_all = 0;

    for (int s = 0; s < NSEC; s++) {
        for (int e = 0; e < NEV; e++) {
            tot[s][e] = 0;
            for (int t = 0; t < nthreads; t++)
                tot[s][e] += acc[t].v[s][e];
        }
        cyc_all += tot[s][0];
    }

    printf("\n========== RESULTADOS PAPI (sumados sobre %d hilos) ==========\n", nthreads);
    printf("%-18s %16s %7s %7s %20s\n",
           "zona", "ciclos", "%", "IPC", "L2 DCM / 1000 ins");
    for (int s = 0; s < NSEC; s++) {
        double cyc = (double)tot[s][0];
        double ins = (double)tot[s][1];
        double l2  = (double)tot[s][2];
        printf("%-18s %16lld %6.1f%% %7.2f %20.3f\n",
               zone_name[s], tot[s][0],
               cyc_all ? 100.0 * cyc / cyc_all : 0.0,
               cyc ? ins / cyc : 0.0,
               ins ? 1000.0 * l2 / ins : 0.0);
    }
    printf("(%% = fracción de los ciclos medidos en las 7 zonas; "
           "la espera en barreras NO está incluida)\n");

    double a = 0.0, c = 0.0, b = 0.0, s = 0.0;
    for (int t = 0; t < nthreads; t++) {
        a += t_wait_bar[t * 8];
        c += t_in_red[t * 8];
        b += t_wait_red[t * 8];
        if (t > 0) s += t_wait_seq[t * 8];   /* el hilo 0 hace el trabajo, no espera */
    }
    printf("\n---------- Tiempos de espera (segundos, promedio por hilo) ----------\n");
    printf("Barrera A, antes de la reduccion (desbalance de computo)     : %.4f\n", a / nthreads);
    printf("Tiempo dentro de la reduccion paralela                       : %.4f\n", c / nthreads);
    printf("Barrera B, tras la reduccion (desbalance de la reduccion)    : %.4f\n", b / nthreads);
    printf("Barrera C, espera a la parte secuencial del hilo 0 (promedio\n"
           "  sobre los hilos distintos de 0)                            : %.4f\n",
           nthreads > 1 ? s / (nthreads - 1) : 0.0);

    if (thread_mismatch)
        printf("\nADVERTENCIA: OpenMP movió algun hilo a otro hilo del SO entre regiones; "
               "las lecturas de PAPI de ese hilo no son confiables.\n");
}

/* ============================================================
   RED NEURONAL (igual que nn_blas_gemm.c)
   ============================================================ */
typedef struct {
    int batch_size;
    float *z;
    float *grad;
} DenseCache;

typedef struct {
    int input_size;
    int output_size;
// FORWARD
    float *weights; // i,j donde i es la neurona y j es el input
    float *bias;    // i, hay uno por neurona
    float *input;
    float *output;
// BACKWARD
    float *grad_weights; // i,j donde i es la neurona y j es el input
    float *grad_bias;    // i, hay uno por neurona
    int initialized;
    DenseCache cache;
} DenseLayer;

typedef struct {
    int num_layers;
    DenseLayer *layers;
} NeuralNetwork;

/* Buffers privados de cada hilo (uno por capa).
   a, z, dz, da guardan maxrows filas (una por ejemplo del bloque del hilo). */
typedef struct {
    float **a;    // activación de la capa l   (maxrows x out)
    float **z;    // pre-activación de la capa l (maxrows x out)
    float **dz;   // dL/dz de la capa l        (maxrows x out)
    float **da;   // dL/da de la capa l        (maxrows x out)
    float **gW;   // gradiente local de pesos  (out x in)
    float **gb;   // gradiente local de bias   (out)
    float *xb;    // entradas del bloque       (maxrows x input_size capa 0)
    float *yb;    // objetivos del bloque      (maxrows x final_size)
} ThreadBuf;

//ReLU
float RELU(float x){
    if (x>0) return x;
    else return 0;
}

float RELU_derivative(float x){
    if (x>0) return 1;
    else return 0;
}
//Fin ReLU

//Sigmoide
float Sigmoide(float x){
    return 1.0f/(1.0f+expf(-x));
}

float Sigmoide_derivative(float x){
    return 1/(expf(x) + expf(-x) + 2);
}
//Fin Sigmoide

//Tanh
float Tanh(float x){
    return tanhf(x);
}

float Tanh_derivative(float x){
    return 4/(expf(x) + expf(-x) + 2);
}
//Fin Tanh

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
    Layer->cache.grad = (float*)malloc(output_size*sizeof(float));
    Layer->cache.z = (float*)malloc(output_size*sizeof(float));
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

void NN_print_layer(NeuralNetwork* neuralnet,int layer_indx){
    DenseLayer layer=neuralnet->layers[layer_indx];
    int output_size = layer.output_size;
    int input_size= layer.input_size;
    printf("Printing layer %d weights W:\n [\n",layer_indx);
    for (int i = 0; i < output_size; i++){
        for (int j = 0; j < input_size; j++){
            printf("%f ",layer.weights[i*input_size+j]);
        }
        printf("\n");
    }
    printf("]\n");
    printf("Printing layer %d bias B:\n [\n",layer_indx);
    for (int i = 0; i < output_size; i++){
        printf("%f\n",layer.bias[i]);
    }
    printf("]\n");
}

/* ---------- buffers por hilo ---------- */
/* maxrows = máximo de ejemplos que procesa un hilo por minibatch */
ThreadBuf *alloc_thread_bufs(NeuralNetwork *nn, int nthreads, int maxrows)
{
    int L = nn->num_layers;
    int final_size = nn->layers[L - 1].output_size;
    int in0 = nn->layers[0].input_size;
    ThreadBuf *tb = (ThreadBuf *)malloc(nthreads * sizeof(ThreadBuf));

    for (int t = 0; t < nthreads; t++) {
        tb[t].a  = (float **)malloc(L * sizeof(float *));
        tb[t].z  = (float **)malloc(L * sizeof(float *));
        tb[t].dz = (float **)malloc(L * sizeof(float *));
        tb[t].da = (float **)malloc(L * sizeof(float *));
        tb[t].gW = (float **)malloc(L * sizeof(float *));
        tb[t].gb = (float **)malloc(L * sizeof(float *));

        for (int l = 0; l < L; l++) {
            int in  = nn->layers[l].input_size;
            int out = nn->layers[l].output_size;
            tb[t].a[l]  = (float *)calloc((size_t)maxrows * out, sizeof(float));
            tb[t].z[l]  = (float *)calloc((size_t)maxrows * out, sizeof(float));
            tb[t].dz[l] = (float *)calloc((size_t)maxrows * out, sizeof(float));
            tb[t].da[l] = (float *)calloc((size_t)maxrows * out, sizeof(float));
            tb[t].gW[l] = (float *)calloc((size_t)in * out, sizeof(float));
            tb[t].gb[l] = (float *)calloc(out, sizeof(float));
        }
        tb[t].xb = (float *)calloc((size_t)maxrows * in0, sizeof(float));
        tb[t].yb = (float *)calloc((size_t)maxrows * final_size, sizeof(float));
    }
    return tb;
}

void free_thread_bufs(ThreadBuf *tb, int nthreads, int L)
{
    for (int t = 0; t < nthreads; t++) {
        for (int l = 0; l < L; l++) {
            free(tb[t].a[l]);  free(tb[t].z[l]);  free(tb[t].dz[l]);
            free(tb[t].da[l]); free(tb[t].gW[l]); free(tb[t].gb[l]);
        }
        free(tb[t].a);  free(tb[t].z);  free(tb[t].dz);
        free(tb[t].da); free(tb[t].gW); free(tb[t].gb);
        free(tb[t].xb); free(tb[t].yb);
    }
    free(tb);
}

int NN_loop(NeuralNetwork *neuralnet, int epochs, float *X, float *Y, int n_examples, int actfunction, int batch_size, float learning_rate){

    int num_layers = neuralnet->num_layers;
    int final_size = neuralnet->layers[num_layers - 1].output_size;

    /* Indices para hacer shuffle */
    int *indices = (int *)malloc(n_examples * sizeof(int));

    /* Activación elegida con punteros a función (un solo bucle de entrenamiento) */
    float (*act)(float);
    float (*dact)(float);

    if (actfunction == 1)      { act = RELU;     dact = RELU_derivative;     }
    else if (actfunction == 2) { act = Sigmoide; dact = Sigmoide_derivative; }
    else                       { act = Tanh;     dact = Tanh_derivative;     }

    /* Buffers privados por hilo, reservados una sola vez */
    int nthreads;
    printf("Maximos threads: %d",omp_get_max_threads());
    printf("Ingresar cantidad de threads: \n");
    scanf("%d",&nthreads);
    if (nthreads > MAXT) {
        printf("nthreads maximo soportado por la instrumentacion: %d\n", MAXT);
        return -1;
    }
    int maxrows = (batch_size + nthreads - 1) / nthreads;
    ThreadBuf *tbufs = alloc_thread_bufs(neuralnet, nthreads, maxrows);

    /* PAPI: un eventset por hilo, creado una sola vez */
    papi_setup_threads(nthreads);

    /*
        ============================
        INICIO DEL ENTRENAMIENTO
        ============================
        Una sola región paralela por época. Los minibatches se siguen ejecutando
        uno tras otro (cada uno usa los pesos que dejó el anterior); el orden lo
        imponen las barreras explícitas de abajo:

          barrera A : todos terminaron de escribir sus gW/gb locales
          barrera B : todas las porciones de la reducción están sumadas
          barrera C : el hilo 0 terminó de actualizar los pesos
    */
    for (int ep = 0; ep < epochs; ep++){

        double loss_avg = 0.0;

        #pragma omp parallel num_threads(nthreads) reduction(+:loss_avg)
        {
            int t = omp_get_thread_num();
            int es = es_arr[t];
            ThreadBuf *tb = &tbufs[t];

            if (!pthread_equal(tid_arr[t], pthread_self()))
                thread_mismatch = 1;

            int in0  = neuralnet->layers[0].input_size;
            int last = num_layers - 1;

            /* ===== Shuffle de los ejemplos y gradientes globales en cero =====
               Lo hace el hilo 0 (master). Los demás esperan en la barrera. */
            #pragma omp master
            {
                random_permutation(indices, n_examples);

                zone_begin(es);                                /* zona 6 */
                for (int layer_indx = 0; layer_indx < num_layers; layer_indx++){
                    int input_size  = neuralnet->layers[layer_indx].input_size;
                    int output_size = neuralnet->layers[layer_indx].output_size;

                    for (int i = 0; i < output_size; i++) {
                        neuralnet->layers[layer_indx].grad_bias[i] = 0.0f;
                    }
                    for (int i = 0; i < output_size; i++) {
                        for (int j = 0; j < input_size; j++) {
                            neuralnet->layers[layer_indx].grad_weights[i * input_size + j] = 0.0f;
                        }
                    }
                }
                zone_end(es, 0, 6);
            }
            #pragma omp barrier

            /* ===== RECORREMOS LOS MINIBATCHES ===== */
            for (int batch_start = 0; batch_start < n_examples; batch_start += batch_size){

                /* Tamaño real del batch (importante para el último minibatch) */
                int current_batch_size = batch_size;
                if (batch_start + batch_size > n_examples) {
                    current_batch_size = n_examples - batch_start;
                }

                /* porción del minibatch que le toca a este hilo */
                int chunk = (current_batch_size + nthreads - 1) / nthreads;
                int b0 = t * chunk;
                int b1 = b0 + chunk;
                if (b1 > current_batch_size) b1 = current_batch_size;
                int m = b1 - b0;   /* ejemplos de este hilo (puede ser 0) */

                /* ---- zona 0: gradientes locales en cero + copia de ejemplos ---- */
                zone_begin(es);
                for (int l = 0; l < num_layers; l++) {
                    int in  = neuralnet->layers[l].input_size;
                    int out = neuralnet->layers[l].output_size;
                    memset(tb->gW[l], 0, (size_t)in * out * sizeof(float));
                    memset(tb->gb[l], 0, out * sizeof(float));
                }
                if (m > 0) {
                    /* juntar los ejemplos (ya shuffleados) en matrices contiguas */
                    for (int r = 0; r < m; r++) {
                        int ex = indices[batch_start + b0 + r];
                        memcpy(tb->xb + (size_t)r * in0,        X + (size_t)ex * in0,        in0 * sizeof(float));
                        memcpy(tb->yb + (size_t)r * final_size, Y + (size_t)ex * final_size, final_size * sizeof(float));
                    }
                }
                zone_end(es, t, 0);

                if (m > 0) {

                    /* ---------- FORWARD: Z = A_prev * W^T + bias ---------- */
                    for (int l = 0; l < num_layers; l++) {
                        DenseLayer *L = &neuralnet->layers[l];
                        int in = L->input_size, out = L->output_size;
                        const float *in_mat = (l == 0) ? tb->xb : tb->a[l - 1];

                        /* ---- zona 1: bias + sgemm ---- */
                        zone_begin(es);
                        /* Z inicializado con el bias en cada fila */
                        for (int r = 0; r < m; r++)
                            memcpy(tb->z[l] + (size_t)r * out, L->bias, out * sizeof(float));

                        cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans,
                                    m, out, in,
                                    1.0f, in_mat, in,
                                          L->weights, in,
                                    1.0f, tb->z[l], out);
                        zone_end(es, t, 1);

                        /* ---- zona 2: activación ---- */
                        zone_begin(es);
                        /* la última capa es lineal (regresión) */
                        for (size_t k = 0; k < (size_t)m * out; k++)
                            tb->a[l][k] = (l == last) ? tb->z[l][k] : act(tb->z[l][k]);
                        zone_end(es, t, 2);
                    }

                    /* ---------- LOSS + dL/da de la última capa (sin medir) ---------- */
                    for (size_t k = 0; k < (size_t)m * final_size; k++) {
                        float error = tb->a[last][k] - tb->yb[k];
                        tb->da[last][k] = error;
                        loss_avg += (0.5 * error * error / final_size) / n_examples;
                    }

                    /* ---------- BACKWARD ---------- */
                    for (int l = num_layers - 1; l >= 0; l--) {
                        DenseLayer *L = &neuralnet->layers[l];
                        int in = L->input_size, out = L->output_size;
                        const float *in_mat = (l == 0) ? tb->xb : tb->a[l - 1];

                        /* ---- zona 3: dZ = dA * act'(Z) y gb ---- */
                        zone_begin(es);
                        for (int r = 0; r < m; r++) {
                            for (int i = 0; i < out; i++) {
                                size_t k = (size_t)r * out + i;
                                float d  = (l == last) ? 1.0f : dact(tb->z[l][k]);
                                float dz = tb->da[l][k] * d;
                                tb->dz[l][k] = dz;
                                tb->gb[l][i] += dz;
                            }
                        }
                        zone_end(es, t, 3);

                        /* ---- zona 4: sgemm de gW y de dA ---- */
                        zone_begin(es);
                        /* gW += dZ^T * A_prev */
                        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans,
                                    out, in, m,
                                    1.0f, tb->dz[l], out,
                                          in_mat, in,
                                    1.0f, tb->gW[l], in);

                        /* dA_prev = dZ * W */
                        if (l > 0) {
                            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasNoTrans,
                                        m, in, out,
                                        1.0f, tb->dz[l], out,
                                              L->weights, in,
                                        0.0f, tb->da[l - 1], in);
                        }
                        zone_end(es, t, 4);
                    }
                }

                /* ===== BARRERA A =====
                   Todos los hilos (incluso los que tuvieron m = 0) deben haber
                   terminado de escribir sus gW/gb locales antes de reducir. */
                double tb0 = omp_get_wtime();
                #pragma omp barrier
                double tb1 = omp_get_wtime();
                t_wait_bar[t * 8] += tb1 - tb0;

                /* ===== REDUCCIÓN DE GRADIENTES EN PARALELO =====
                   Cada hilo suma, en su porción contigua de los parámetros de cada
                   capa, los gradientes locales de TODOS los hilos. Cada porción
                   tiene un único dueño: no hay carreras ni locks. */
                zone_begin(es);                                /* zona 5 */
                for (int l = 0; l < num_layers; l++) {
                    DenseLayer *L = &neuralnet->layers[l];

                    /* pesos: out*in elementos */
                    size_t n  = (size_t)L->input_size * L->output_size;
                    size_t s0 = n * (size_t)t       / (size_t)nthreads;
                    size_t s1 = n * (size_t)(t + 1) / (size_t)nthreads;
                    for (int tt = 0; tt < nthreads; tt++) {
                        const float *src = tbufs[tt].gW[l];
                        for (size_t k = s0; k < s1; k++)
                            L->grad_weights[k] += src[k];
                    }

                    /* bias: out elementos */
                    size_t nb  = (size_t)L->output_size;
                    size_t b_0 = nb * (size_t)t       / (size_t)nthreads;
                    size_t b_1 = nb * (size_t)(t + 1) / (size_t)nthreads;
                    for (int tt = 0; tt < nthreads; tt++) {
                        const float *src = tbufs[tt].gb[l];
                        for (size_t k = b_0; k < b_1; k++)
                            L->grad_bias[k] += src[k];
                    }
                }
                zone_end(es, t, 5);
                double tr1 = omp_get_wtime();
                t_in_red[t * 8] += tr1 - tb1;

                /* ===== BARRERA B =====
                   Toda la reducción terminó: los gradientes globales están
                   completos y nadie leerá ya los gW locales de los demás. */
                #pragma omp barrier
                t_wait_red[t * 8] += omp_get_wtime() - tr1;

                /* ===== PROMEDIAR, ACTUALIZAR PESOS Y PONER LOS GRADIENTES
                         GLOBALES EN CERO PARA EL SIGUIENTE MINIBATCH =====
                   Lo hace el hilo 0 (igual que antes se hacía en serie entre regiones). */
                #pragma omp master
                {
                    zone_begin(es);                            /* zona 6 */
                    for (int layer_indx = 0; layer_indx < num_layers; layer_indx++)
                    {
                        int input_size  = neuralnet->layers[layer_indx].input_size;
                        int output_size = neuralnet->layers[layer_indx].output_size;

                        for (int i = 0; i < output_size; i++)
                        {
                            neuralnet->layers[layer_indx].grad_bias[i] /= current_batch_size;
                        }

                        for (int i = 0; i < output_size; i++)
                        {
                            for (int j = 0; j < input_size; j++){
                                neuralnet->layers[layer_indx].grad_weights[i * input_size + j] /= current_batch_size;
                            }
                        }
                    }

                    /* ===== ACTUALIZAR PESOS ===== */
                    for (int layer_indx = 0; layer_indx < num_layers; layer_indx++)
                    {
                        int input_size  = neuralnet->layers[layer_indx].input_size;
                        int output_size = neuralnet->layers[layer_indx].output_size;

                        for (int i = 0; i < output_size; i++)
                        {
                            neuralnet->layers[layer_indx].bias[i] -= learning_rate * neuralnet->layers[layer_indx].grad_bias[i];

                            for (int j = 0; j < input_size; j++){
                                neuralnet->layers[layer_indx].weights[i * input_size + j] -= learning_rate * neuralnet->layers[layer_indx].grad_weights[i * input_size + j];
                            }
                        }
                    }

                    /* gradientes globales en cero para el siguiente minibatch */
                    for (int layer_indx = 0; layer_indx < num_layers; layer_indx++)
                    {
                        int input_size  = neuralnet->layers[layer_indx].input_size;
                        int output_size = neuralnet->layers[layer_indx].output_size;

                        for (int i = 0; i < output_size; i++) {
                            neuralnet->layers[layer_indx].grad_bias[i] = 0.0f;
                        }
                        for (int i = 0; i < output_size; i++) {
                            for (int j = 0; j < input_size; j++) {
                                neuralnet->layers[layer_indx].grad_weights[i * input_size + j] = 0.0f;
                            }
                        }
                    }
                    zone_end(es, 0, 6);
                }

                /* ===== BARRERA C =====
                   Los pesos ya están actualizados: ahora sí se puede empezar el
                   siguiente minibatch (y reescribir los gW locales). */
                double tc0 = omp_get_wtime();
                #pragma omp barrier
                t_wait_seq[t * 8] += omp_get_wtime() - tc0;
            }
        } /* fin parallel (una vez por época) */

        printf("Epoch %d, Loss: %f\n", ep, loss_avg);
    }

    papi_report(nthreads);
    papi_teardown_threads(nthreads);

    free_thread_bufs(tbufs, nthreads, num_layers);
    free(indices);

    return 0;
}

int main(){
    /* ---- PAPI ---- */
    int retval = PAPI_library_init(PAPI_VER_CURRENT);
    if (retval != PAPI_VER_CURRENT) {
        printf("PAPI initialization error\n");
        return 1;
    }
    if (PAPI_thread_init((unsigned long (*)(void))pthread_self) != PAPI_OK) {
        printf("PAPI_thread_init error\n");
        return 1;
    }
    printf("PAPI initialized successfully\n");

    NeuralNetwork* neuralnet = (NeuralNetwork*)malloc(sizeof(NeuralNetwork));
    srand(420);
    srand48(420);
    NN_init(neuralnet,4);

    int input_size = 1;
    int n_examples = pow(2,20);
    int n_epochs = 16;
    int batch_size=1024;

    //printf("Ingresar tamaño bath size: \n");
    //scanf("%d",&batch_size);
    float learning_rate = 0.01f;
    int out_size = 1;
    float *X = (float*)malloc(input_size*n_examples*sizeof(float));
    for (int i = 0; i < n_examples; i++) X[i]=drand48();
    float *Y = (float*)malloc(out_size*n_examples*sizeof(float));
    for (int i = 0; i < n_examples; i++) Y[i]=2*X[i]*X[i]+1;
    printf("Decida la funcion de activacion: 1)ReLU 2)Sigmoide 3)Tanh\n");
    int actfunction;
    scanf("%d",&actfunction);
    NN_Layer_innit(neuralnet,0,input_size,8,actfunction);
    NN_Layer_innit(neuralnet,1,8,8,actfunction);
    NN_Layer_innit(neuralnet,2,8,8,actfunction);
    NN_Layer_innit(neuralnet,3,8,out_size,actfunction);
    //NN_print_layer(neuralnet,0);
    //NN_print_layer(neuralnet,1);
    double start = omp_get_wtime();
    NN_loop(neuralnet,n_epochs,X,Y,n_examples,actfunction, batch_size, learning_rate);
    double end = omp_get_wtime();
    printf("Esto tardo %lf (con instrumentacion PAPI)\n",end-start);

    PAPI_shutdown();
    return 0;
}
