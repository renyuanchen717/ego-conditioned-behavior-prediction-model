// LQR design matrix column zero has its own weights. Each subsequent
// column repeats the same row weights below a staircase of leading zeros.
#include <algorithm>
#include <cstddef>

extern "C" void profile_gram(const double* design, double* gram,
                             std::size_t batch, std::size_t rows,
                             std::size_t cols, std::size_t stride) {
    for (std::size_t b = 0; b < batch; ++b) {
        for (std::size_t j = 0; j < cols; ++j) {
            double first = 0.0, diagonal = 0.0;
            for (std::size_t r = j * stride; r < rows; ++r) {
                const double v = design[r * cols + j];
                first += design[r * cols] * v;
                diagonal += v * v;
            }
            gram[j] = gram[j * cols] = first;
            for (std::size_t i = 1; i <= j; ++i)
                gram[i * cols + j] = gram[j * cols + i] = diagonal;
        }
        design += rows * cols;
        gram += cols * cols;
    }
}
