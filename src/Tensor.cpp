// Tensor.cpp : Defines the core class required for creating tensors.
//

#include "Tensor.h"
#include <algorithm>
#include <cassert>
#include <cstddef>
#if defined(__AVX512F__)
#include <immintrin.h>
#endif

Tensor::Tensor(const std::vector<int>& shape) : _shape(shape) {
    int total_size = 1;
    for (int dim : _shape) {
        total_size *= dim;
    }
    _data.resize(total_size, 0.0f);
}

const std::vector<int>& Tensor::getShape() const {
    return _shape;
}

int Tensor::getSize() const {
    // return 32-bit instead of 64-bit
    return static_cast<int>(_data.size());
}

const std::vector<float>& Tensor::getData() const {
    return _data;
}

Tensor Tensor::operator+(const Tensor& other) const {
    assert(_shape == other.getShape() && "Tensor shapes must match for addition.");

    Tensor result(_shape);
    const std::vector<float>& other_data = other.getData();

    for (int i = 0; i < _data.size(); ++i) {
        result._data[i] = _data[i] + other_data[i];
    }

    return result;
}

Tensor Tensor::operator+(float scalar) const {
    Tensor result(_shape);

    for (int i = 0; i < _data.size(); ++i) {
        result._data[i] = _data[i] + scalar;
    }

    return result;
}

Tensor Tensor::operator-(const Tensor& other) const {
    assert(_shape == other.getShape() && "Tensor shapes must match for subtraction.");

    Tensor result(_shape);
    const std::vector<float>& other_data = other.getData();

    for (int i = 0; i < _data.size(); ++i) {
        result._data[i] = _data[i] - other_data[i];
    }

    return result;
}

Tensor Tensor::operator-(float scalar) const {
    Tensor result(_shape);

    for (int i = 0; i < _data.size(); ++i) {
        result._data[i] = _data[i] - scalar;
    }

    return result;
}

Tensor Tensor::operator*(const Tensor& other) const {
    assert(_shape == other.getShape() && "Tensor shapes must match for multiplication.");

    Tensor result(_shape);
    const std::vector<float>& other_data = other.getData();

    for (int i = 0; i < _data.size(); ++i) {
        result._data[i] = _data[i] * other_data[i];
    }

    return result;
}

Tensor Tensor::operator*(float scalar) const {
    Tensor result(_shape);

    for (int i = 0; i < _data.size(); ++i) {
        result._data[i] = _data[i] * scalar;
    }

    return result;
}

Tensor Tensor::operator/(const Tensor& other) const {
    assert(_shape == other.getShape() && "Tensor shapes must match for division.");

    Tensor result(_shape);
    const std::vector<float>& other_data = other.getData();

    for (int i = 0; i < _data.size(); ++i) {
        result._data[i] = _data[i] / other_data[i];
    }

    return result;
}

Tensor Tensor::operator/(float scalar) const {
    Tensor result(_shape);

    for (int i = 0; i < _data.size(); ++i) {
        result._data[i] = _data[i] / scalar;
    }

    return result;
}

#if defined(__AVX512F__)
namespace {

    constexpr int MR = 4;  // rows of C held in registers per micro-kernel
    constexpr int NR = 32; // columns of C held in registers per micro-kernel (2 x 16 floats)

    // Register-blocked micro-kernel: keeps an MR x NR block of C in registers across the whole k range.
    /**
     * @brief Computes C[i..i+MR)[j..j+NR) += A[i..i+MR)[k0..k1) * B[k0..k1)[j..j+NR).
     * @param A Row-major A, row length `inner`.
     * @param B Row-major B, row length `cols`.
     * @param C Row-major C, row length `cols`.
     */
    inline void micro_kernel_4x32(const float* A, const float* B, float* C,
        int inner, int cols, int i, int j, int k0, int k1) {
        float* c0 = C + static_cast<std::size_t>(i) * cols + j;
        float* c1 = c0 + cols;
        float* c2 = c1 + cols;
        float* c3 = c2 + cols;

        // 8 accumulators (4 rows x 2 vectors) stay in registers for the whole k loop
        __m512 acc00 = _mm512_loadu_ps(c0), acc01 = _mm512_loadu_ps(c0 + 16);
        __m512 acc10 = _mm512_loadu_ps(c1), acc11 = _mm512_loadu_ps(c1 + 16);
        __m512 acc20 = _mm512_loadu_ps(c2), acc21 = _mm512_loadu_ps(c2 + 16);
        __m512 acc30 = _mm512_loadu_ps(c3), acc31 = _mm512_loadu_ps(c3 + 16);

        const float* a0 = A + static_cast<std::size_t>(i) * inner;
        const float* a1 = a0 + inner;
        const float* a2 = a1 + inner;
        const float* a3 = a2 + inner;

        for (int k = k0; k < k1; ++k) {
            const float* b_row = B + static_cast<std::size_t>(k) * cols + j;
            const __m512 b0 = _mm512_loadu_ps(b_row);      // each B vector is reused for all 4 rows
            const __m512 b1 = _mm512_loadu_ps(b_row + 16);

            __m512 a = _mm512_set1_ps(a0[k]);
            acc00 = _mm512_fmadd_ps(a, b0, acc00); acc01 = _mm512_fmadd_ps(a, b1, acc01);
            a = _mm512_set1_ps(a1[k]);
            acc10 = _mm512_fmadd_ps(a, b0, acc10); acc11 = _mm512_fmadd_ps(a, b1, acc11);
            a = _mm512_set1_ps(a2[k]);
            acc20 = _mm512_fmadd_ps(a, b0, acc20); acc21 = _mm512_fmadd_ps(a, b1, acc21);
            a = _mm512_set1_ps(a3[k]);
            acc30 = _mm512_fmadd_ps(a, b0, acc30); acc31 = _mm512_fmadd_ps(a, b1, acc31);
        }

        _mm512_storeu_ps(c0, acc00); _mm512_storeu_ps(c0 + 16, acc01);
        _mm512_storeu_ps(c1, acc10); _mm512_storeu_ps(c1 + 16, acc11);
        _mm512_storeu_ps(c2, acc20); _mm512_storeu_ps(c2 + 16, acc21);
        _mm512_storeu_ps(c3, acc30); _mm512_storeu_ps(c3 + 16, acc31);
    }

} // namespace
#endif

Tensor Tensor::matmul(const Tensor& a, const Tensor& b) {
    assert(a.getShape().size() == 2 && "Matrix A must be 2D");
    assert(b.getShape().size() == 2 && "Matrix B must be 2D");

    const int rows = a.getShape()[0];  // rows of A and C
    const int inner = a.getShape()[1]; // cols of A == rows of B
    const int cols = b.getShape()[1];  // cols of B and C

    assert(inner == b.getShape()[0] && "Inner dimensions must match for matmul");

    Tensor result({ rows, cols }); // constructor zero-initializes

    const float* A = a._data.data();
    const float* B = b._data.data();
    float* C = result._data.data();

    // Tile sizes per path: the register-blocked AVX-512 kernel benefits from larger blocks,
    // the scalar path from smaller ones; retune for the target CPU's L1/L2 sizes
#if defined(__AVX512F__)
    constexpr int TILE_I = 128;
    constexpr int TILE_J = 128;
    constexpr int TILE_K = 256;
#else
    constexpr int TILE_I = 64;
    constexpr int TILE_J = 64;
    constexpr int TILE_K = 64;
#endif
#if defined(__AVX512F__)
    constexpr int VEC = 16; // floats per 512-bit register
#endif

    // Parallelize over output tiles only, so each thread owns its own block of C
#pragma omp parallel for collapse(2) schedule(static)
    for (int ii = 0; ii < rows; ii += TILE_I) {
        for (int jj = 0; jj < cols; jj += TILE_J) {
            const int i_end = std::min(ii + TILE_I, rows);
            const int j_end = std::min(jj + TILE_J, cols);

            for (int kk = 0; kk < inner; kk += TILE_K) {
                const int k_end = std::min(kk + TILE_K, inner);

                int i = ii;
#if defined(__AVX512F__)
                // Full MR x NR blocks go through the register-blocked micro-kernel
                for (; i + MR <= i_end; i += MR) {
                    int jb = jj;
                    for (; jb + NR <= j_end; jb += NR) {
                        micro_kernel_4x32(A, B, C, inner, cols, i, jb, kk, k_end);
                    }
                    // Columns left over at the tile edge use the row-at-a-time path below
                    for (int r = i; r < i + MR; ++r) {
                        float* c_row = C + static_cast<std::size_t>(r) * cols;
                        for (int k = kk; k < k_end; ++k) {
                            const float a_val = A[static_cast<std::size_t>(r) * inner + k];
                            const float* b_row = B + static_cast<std::size_t>(k) * cols;
                            for (int j = jb; j < j_end; ++j) {
                                c_row[j] += a_val * b_row[j];
                            }
                        }
                    }
                }
#endif
                for (; i < i_end; ++i) {
                    float* c_row = C + static_cast<std::size_t>(i) * cols;

                    for (int k = kk; k < k_end; ++k) {
                        const float a_val = A[static_cast<std::size_t>(i) * inner + k];
                        const float* b_row = B + static_cast<std::size_t>(k) * cols;
                        int j = jj;

#if defined(__AVX512F__)
                        const __m512 a_vec = _mm512_set1_ps(a_val); // broadcast A[i][k] to all 16 lanes
                        for (; j + VEC <= j_end; j += VEC) {
                            __m512 c_vec = _mm512_loadu_ps(c_row + j);
                            const __m512 b_vec = _mm512_loadu_ps(b_row + j);
                            c_vec = _mm512_fmadd_ps(a_vec, b_vec, c_vec);
                            _mm512_storeu_ps(c_row + j, c_vec);
                        }
                        if (j < j_end) {
                            // Mask off lanes past the tile edge so loads and stores stay in bounds
                            const __mmask16 mask = static_cast<__mmask16>((1u << (j_end - j)) - 1u);
                            __m512 c_vec = _mm512_maskz_loadu_ps(mask, c_row + j);
                            const __m512 b_vec = _mm512_maskz_loadu_ps(mask, b_row + j);
                            c_vec = _mm512_fmadd_ps(a_vec, b_vec, c_vec);
                            _mm512_mask_storeu_ps(c_row + j, mask, c_vec);
                            j = j_end;
                        }
#endif
                        for (; j < j_end; ++j) { // scalar path (no AVX-512)
                            c_row[j] += a_val * b_row[j];
                        }
                    }
                }
            }
        }
    }
    return result;
}

Tensor Tensor::transpose(const Tensor& a) {
    // Currently assuming 2D.
    assert(a.getShape().size() == 2 && "Transpose currently supports 2D matrices.");

    int rows = a.getShape()[0];
    int cols = a.getShape()[1];

    Tensor result({ cols, rows });

    // L1 cache lines.
    const int BLOCK = 32;

    // block by block
    for (int i = 0; i < rows; i += BLOCK) {
        for (int j = 0; j < cols; j += BLOCK) {

            // Transpose within block
            // std::min handles multiples of BLOCK
            int i_max = std::min(i + BLOCK, rows);
            int j_max = std::min(j + BLOCK, cols);

            for (int i_block = i; i_block < i_max; ++i_block) {
                for (int j_block = j; j_block < j_max; ++j_block) {
                    result._data[j_block * rows + i_block] = a._data[i_block * cols + j_block];
                }
            }
        }
    }

    return result;
}