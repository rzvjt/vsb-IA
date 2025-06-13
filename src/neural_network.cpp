#include "display.hpp"
#include <opencv2/opencv.hpp>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <vector>

#define LAMBDA 1.0
#define ETA 0.1
#define SQR(x) ((x) * (x))



struct NeuralNetwork {
    int* numNeurons;
    int numLayers;
    double*** weights;
    double* inVector;
    double* outVector;
    double** activations;
    double** gradients;
};


void randomize(double *data, int size) {
    for (int i = 0; i < size; i++) {
        data[i] = (double)std::rand() / (RAND_MAX);
    }
}


NeuralNetwork* createNN(int inputNeurons, int hiddenNeurons, int outputNeurons) {
    std::srand(std::time(NULL));
    NeuralNetwork *network = new NeuralNetwork;
    network->numNeurons = new int[3];
    network->numNeurons[0] = inputNeurons;
    network->numNeurons[1] = hiddenNeurons;
    network->numNeurons[2] = outputNeurons;
    network->numLayers = 3;
    network->weights = new double **[network->numLayers - 1];
    for (int k = 0; k < network->numLayers - 1; k++) {
        network->weights[k] = new double *[network->numNeurons[k + 1]];
        for (int j = 0; j < network->numNeurons[k + 1]; j++) {
            network->weights[k][j] = new double[network->numNeurons[k]];
            randomize(network->weights[k][j], network->numNeurons[k]);
        }
    }
    network->activations = new double *[network->numLayers];
    for (int k = 0; k < network->numLayers; k++) {
        network->activations[k] = new double[network->numNeurons[k]];
        std::memset(network->activations[k], 0, sizeof(double) * network->numNeurons[k]);
    }
    network->inVector = network->activations[0];
    network->outVector = network->activations[network->numLayers - 1];
    network->gradients = new double *[network->numLayers];
    for (int k = 0; k < network->numLayers; k++) {
        network->gradients[k] = new double[network->numNeurons[k]];
        std::memset(network->gradients[k], 0, sizeof(double) * network->numNeurons[k]);
    }
    return network;
}


void releaseNN(NeuralNetwork *&network) {
    for (int k = 0; k < network->numLayers - 1; k++) {
        for (int j = 0; j < network->numNeurons[k + 1]; j++) {
            delete[] network->weights[k][j];
        }
        delete[] network->weights[k];
    }
    delete[] network->weights;
    for (int k = 0; k < network->numLayers; k++) {
        delete[] network->activations[k];
    }
    delete[] network->activations;
    for (int k = 0; k < network->numLayers; k++) {
        delete[] network->gradients[k];
    }
    delete[] network->gradients;
    delete[] network->numNeurons;
    delete network;
    network = NULL;
}


double sigmoid(double x) {
    return 1.0 / (1.0 + std::exp(-LAMBDA * x));
}


double sigmoidDerivative(double y) {
    return LAMBDA * y * (1.0 - y);
}


void feedforward(NeuralNetwork *network) {
    for (int layer = 1; layer < network->numLayers; ++layer) {
        for (int j = 0; j < network->numNeurons[layer]; ++j) {
            double sum = 0.0;
            for (int i = 0; i < network->numNeurons[layer - 1]; ++i) {
                sum += network->weights[layer - 1][j][i] * network->activations[layer - 1][i];
            }
            network->activations[layer][j] = sigmoid(sum);
        }
    }
}


double backpropagation(NeuralNetwork *network, double *target) {
    int last = network->numLayers - 1;
    double error = 0.0;
    // Compute output layer gradients
    for (int i = 0; i < network->numNeurons[last]; ++i) {
        double out = network->activations[last][i];
        double delta = (target[i] - out);
        network->gradients[last][i] = delta * sigmoidDerivative(out);
        error += SQR(delta);
    }
    // Propagate gradients backward
    for (int layer = last - 1; layer > 0; --layer) {
        for (int i = 0; i < network->numNeurons[layer]; ++i) {
            double sum = 0.0;
            for (int j = 0; j < network->numNeurons[layer + 1]; ++j) {
                sum += network->weights[layer][j][i] * network->gradients[layer + 1][j];
            }
            double out = network->activations[layer][i];
            network->gradients[layer][i] = sum * sigmoidDerivative(out);
        }
    }
    // Update weights
    for (int layer = 0; layer < network->numLayers - 1; ++layer) {
        for (int j = 0; j < network->numNeurons[layer + 1]; ++j) {
            for (int i = 0; i < network->numNeurons[layer]; ++i) {
                double deltaWeight = ETA * network->gradients[layer + 1][j] * network->activations[layer][i];
                network->weights[layer][j][i] += deltaWeight;
            }
        }
    }
    return error;
}


void setInput(NeuralNetwork *network, double *in, bool verbose = false) {
    std::memcpy(network->inVector, in, sizeof(double) * network->numNeurons[0]);
    if (verbose) {
        printf("input=(");
        for (int i = 0; i < network->numNeurons[0]; i++) {
            printf("%0.3f", network->inVector[i]);
            if (i < network->numNeurons[0] - 1) {
                printf(", ");
            }
        }
        printf(")\n");
    }
}


int getOutput(NeuralNetwork *network, bool verbose = false) {
    double max = 0.0;
    int max_i = 0;
    if (verbose) printf(" output=");
    for (int i = 0; i < network->numNeurons[network->numLayers - 1]; i++) {
        if (verbose) printf("%0.3f ", network->outVector[i]);
        if (network->outVector[i] > max) {
            max = network->outVector[i];
            max_i = i;
        }
    }
    if (verbose) printf(" -> %d\n", max_i);
    if (network->outVector[0] > network->outVector[1]
            && network->outVector[0] - network->outVector[1] < 0.1) return 2;
    return max_i;
}


void train(NeuralNetwork *network) {
    int n = 1000;
    double **trainingSet = new double *[n];
    for (int i = 0; i < n; i++) {
        trainingSet[i] = new double[network->numNeurons[0] + network->numNeurons[network->numLayers - 1]];
        bool classA = i % 2;
        for (int j = 0; j < network->numNeurons[0]; j++) {
            if (classA) {
                trainingSet[i][j] = 0.1 * (double)std::rand() / (RAND_MAX) + 0.6;
            }
            else {
                trainingSet[i][j] = 0.1 * (double)std::rand() / (RAND_MAX) + 0.2;
            }
        }
        trainingSet[i][network->numNeurons[0]] = (classA) ? 1.0 : 0.0;
        trainingSet[i][network->numNeurons[0] + 1] = (classA) ? 0.0 : 1.0;
    }
    double error = 1.0;
    int i = 0;
    while (error > 0.001) {
        setInput(network, trainingSet[i % n]);
        feedforward(network);
        error = backpropagation(network, &trainingSet[i % n][network->numNeurons[0]]);
        i++;
        printf("\rerr=%0.3f", error);
    }
    printf(" (%d iterations)\n", i);
    for (int i = 0; i < n; i++) {
        delete[] trainingSet[i];
    }
    delete[] trainingSet;
}


void test(NeuralNetwork *network, int num_samples = 10) {
    double *in = new double[network->numNeurons[0]];
    int num_err = 0;
    for (int n = 0; n < num_samples; n++) {
        bool classA = std::rand() % 2;
        for (int j = 0; j < network->numNeurons[0]; j++) {
            if (classA) {
                in[j] = 0.1 * (double)std::rand() / (RAND_MAX) + 0.6;
            }
            else {
                in[j] = 0.1 * (double)std::rand() / (RAND_MAX) + 0.2;
            }
        }
        printf("expected: %d\n", !classA);
        setInput(network, in, true);
        feedforward(network);
        int output = getOutput(network, true);
        if (output == classA) num_err++;
        printf("\n");
    }
    double err = (double)num_err / num_samples;
    printf("test error: %.2f\n", err);
}


// Classifies every point of the 2D input space: class 0 (inputs around 0.65),
// class 1 (inputs around 0.25) or 2 (uncertain), and marks the training areas.
cv::Mat decisionMap(NeuralNetwork *network, int size = 300) {
    const cv::Vec3b classColors[3] = {{60, 60, 220}, {220, 130, 40}, {200, 200, 200}};
    cv::Mat map(size, size, CV_8UC3);
    double in[2];
    for (int y = 0; y < size; ++y) {
        for (int x = 0; x < size; ++x) {
            in[0] = (x + 0.5) / size;
            in[1] = 1.0 - (y + 0.5) / size;
            setInput(network, in);
            feedforward(network);
            map.at<cv::Vec3b>(y, x) = classColors[getOutput(network)];
        }
    }
    auto toPixel = [size](double v0, double v1) {
        return cv::Point(static_cast<int>(v0 * size), static_cast<int>((1.0 - v1) * size));
    };
    cv::rectangle(map, toPixel(0.6, 0.7), toPixel(0.7, 0.6), cv::Scalar(0, 0, 0), 1);
    cv::rectangle(map, toPixel(0.2, 0.3), toPixel(0.3, 0.2), cv::Scalar(0, 0, 0), 1);
    cv::putText(map, "class 0", toPixel(0.6, 0.75), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    cv::putText(map, "class 1", toPixel(0.2, 0.35), cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(0, 0, 0), 1, cv::LINE_AA);
    return map;
}


int main() {
    NeuralNetwork *network = createNN(2, 4, 2);
    train(network);
    test(network, 100);
    show("Decision map", decisionMap(network));
    waitForKey();
    releaseNN(network);
}
