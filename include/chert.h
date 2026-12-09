/* SPDX-License-Identifier: MIT OR Apache-2.0 */
#ifndef CHERT_H
#define CHERT_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) || defined(__CYGWIN__)
#  ifndef CHERT_USE_DLL
#    define CHERT_USE_DLL 0
#  endif
#  if defined(CHERT_BUILDING_DLL)
#    define CHERT_API __declspec(dllexport)
#  elif CHERT_USE_DLL
#    define CHERT_API __declspec(dllimport)
#  else
#    define CHERT_API
#  endif
#else
#  define CHERT_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef enum ChertStatus {
    CHERT_OK = 0,
    CHERT_ERR_OOM = 1,
    CHERT_ERR_NULL_ARG = 2,
    CHERT_ERR_DIV_BY_ZERO = 3,
    CHERT_ERR_NOT_INVERTIBLE = 4,
    CHERT_ERR_NON_EXACT = 5,
    CHERT_ERR_INVALID_BASE = 6,
    CHERT_ERR_INVALID_SYNTAX = 7,
    CHERT_ERR_NEGATIVE_OPERAND = 8,
    CHERT_ERR_OVERFLOW = 9,
    CHERT_ERR_DIMENSION_MISMATCH = 10,
    CHERT_ERR_NOT_SQUARE = 11,
    CHERT_ERR_SINGULAR_MATRIX = 12,
    CHERT_ERR_RING_MISMATCH = 13,
    CHERT_ERR_INVALID_VARIABLE = 14,
    CHERT_ERR_INVALID_SERIES = 15,
    CHERT_ERR_MALFORMED_WIRE = 16,
    CHERT_ERR_OUT_OF_BOUNDS = 17,
    CHERT_ERR_ZERO_POLYNOMIAL = 18,
    CHERT_ERR_INVALID_INTERVAL = 19
} ChertStatus;

typedef enum ChertMonomialOrder {
    CHERT_ORDER_LEX = 0,
    CHERT_ORDER_DEGLEX = 1,
    CHERT_ORDER_DEGREVLEX = 2
} ChertMonomialOrder;

typedef enum ChertSolveKind {
    CHERT_SOLVE_UNIQUE = 0,
    CHERT_SOLVE_UNDERDETERMINED = 1,
    CHERT_SOLVE_INCONSISTENT = 2
} ChertSolveKind;

typedef struct ChertInteger ChertInteger;
typedef struct ChertRational ChertRational;
typedef struct ChertPolynomialInteger ChertPolynomialInteger;
typedef struct ChertPolynomialRational ChertPolynomialRational;
typedef struct ChertPolynomialFactorization ChertPolynomialFactorization;
typedef struct ChertMultivariatePolynomialInteger ChertMultivariatePolynomialInteger;
typedef struct ChertMultivariatePolynomialRational ChertMultivariatePolynomialRational;
typedef struct ChertMatrixInteger ChertMatrixInteger;
typedef struct ChertMatrixRational ChertMatrixRational;
typedef struct ChertMatrixSolveResult ChertMatrixSolveResult;
typedef struct ChertRealRoots ChertRealRoots;
typedef struct ChertPartialFractions ChertPartialFractions;
typedef struct ChertRationalIntegral ChertRationalIntegral;
typedef struct ChertMultivariateFactorization ChertMultivariateFactorization;
typedef struct ChertGroebnerBasis ChertGroebnerBasis;

CHERT_API const char *chert_version(void);
CHERT_API void chert_free_string(char *str);
CHERT_API void chert_free_bytes(uint8_t *buf, size_t len);
CHERT_API void *chert_alloc_scratch(size_t byte_len);
CHERT_API void chert_free_scratch(void *buf, size_t byte_len);

/* ---- Layer 0: Integer ---- */
CHERT_API ChertStatus chert_integer_create(ChertInteger **out);
CHERT_API ChertStatus chert_integer_from_i64(int64_t value, ChertInteger **out);
CHERT_API ChertStatus chert_integer_from_str(const char *str, size_t len, uint8_t base, ChertInteger **out);
CHERT_API ChertStatus chert_integer_from_wire(const uint8_t *buf, size_t len, ChertInteger **out);
CHERT_API ChertStatus chert_integer_to_wire(const ChertInteger *val, uint8_t **out_buf, size_t *out_len);
CHERT_API void chert_integer_destroy(ChertInteger *val);

CHERT_API ChertStatus chert_integer_to_i64(const ChertInteger *val, int64_t *out);
CHERT_API ChertStatus chert_integer_to_f64(const ChertInteger *val, double *out);
CHERT_API ChertStatus chert_integer_to_str(const ChertInteger *val, int8_t base, char **out_str, size_t *out_len);
CHERT_API ChertStatus chert_integer_cmp(const ChertInteger *a, const ChertInteger *b, int32_t *out_cmp);

CHERT_API ChertStatus chert_integer_add(ChertInteger *dst, const ChertInteger *a, const ChertInteger *b);
CHERT_API ChertStatus chert_integer_sub(ChertInteger *dst, const ChertInteger *a, const ChertInteger *b);
CHERT_API ChertStatus chert_integer_mul(ChertInteger *dst, const ChertInteger *a, const ChertInteger *b);
CHERT_API ChertStatus chert_integer_divrem_trunc(
    ChertInteger *q,
    ChertInteger *r,
    const ChertInteger *n,
    const ChertInteger *d
);
CHERT_API ChertStatus chert_integer_gcd(ChertInteger *dst, const ChertInteger *a, const ChertInteger *b);

/* ---- Layer 0: Rational ---- */
CHERT_API ChertStatus chert_rational_create(ChertRational **out);
CHERT_API ChertStatus chert_rational_from_i64(int64_t num, int64_t den, ChertRational **out);
CHERT_API ChertStatus chert_rational_from_str(const char *str, size_t len, uint8_t base, ChertRational **out);
CHERT_API ChertStatus chert_rational_from_wire(const uint8_t *buf, size_t len, ChertRational **out);
CHERT_API ChertStatus chert_rational_to_wire(const ChertRational *val, uint8_t **out_buf, size_t *out_len);
CHERT_API void chert_rational_destroy(ChertRational *val);

CHERT_API ChertStatus chert_rational_to_str(const ChertRational *val, int8_t base, char **out_str, size_t *out_len);
CHERT_API ChertStatus chert_rational_to_f64(const ChertRational *val, double *out);
CHERT_API ChertStatus chert_rational_add(ChertRational *dst, const ChertRational *a, const ChertRational *b);
CHERT_API ChertStatus chert_rational_sub(ChertRational *dst, const ChertRational *a, const ChertRational *b);
CHERT_API ChertStatus chert_rational_mul(ChertRational *dst, const ChertRational *a, const ChertRational *b);
CHERT_API ChertStatus chert_rational_div(ChertRational *dst, const ChertRational *a, const ChertRational *b);

/* ---- Layer 0: Primes ---- */
CHERT_API bool chert_is_prime_u64(uint64_t n);
CHERT_API bool chert_next_prime_u64(uint64_t n, uint64_t *out_prime);

/* ---- Layer 1: PolynomialInteger ---- */
CHERT_API ChertStatus chert_polynomial_integer_from_i64(
    const int64_t *coeffs,
    size_t len,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_from_integers(
    const ChertInteger *const *coeffs,
    size_t len,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_from_monomial(
    const ChertInteger *coeff,
    size_t deg,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_clone(
    const ChertPolynomialInteger *poly,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_from_wire(
    const uint8_t *buf,
    size_t len,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_to_wire(
    const ChertPolynomialInteger *poly,
    uint8_t **out_buf,
    size_t *out_len
);
CHERT_API void chert_polynomial_integer_destroy(ChertPolynomialInteger *poly);
CHERT_API int64_t chert_polynomial_integer_degree(const ChertPolynomialInteger *poly);
CHERT_API size_t chert_polynomial_integer_len(const ChertPolynomialInteger *poly);
CHERT_API bool chert_polynomial_integer_is_zero(const ChertPolynomialInteger *poly);
CHERT_API bool chert_polynomial_integer_is_one(const ChertPolynomialInteger *poly);
CHERT_API bool chert_polynomial_integer_is_monic(const ChertPolynomialInteger *poly);
CHERT_API bool chert_polynomial_integer_eql(const ChertPolynomialInteger *a, const ChertPolynomialInteger *b);
CHERT_API uint64_t chert_polynomial_integer_hash(const ChertPolynomialInteger *poly);
CHERT_API ChertStatus chert_polynomial_integer_coeff(
    const ChertPolynomialInteger *poly,
    size_t index,
    ChertInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_coeff_f64(
    const ChertPolynomialInteger *poly,
    size_t index,
    double *out
);
CHERT_API ChertStatus chert_polynomial_integer_leading_coeff(
    const ChertPolynomialInteger *poly,
    ChertInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_content(
    const ChertPolynomialInteger *poly,
    ChertInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_primitive_part(
    const ChertPolynomialInteger *poly,
    ChertInteger **out_content,
    ChertPolynomialInteger **out_prim
);
CHERT_API ChertStatus chert_polynomial_integer_to_str(
    const ChertPolynomialInteger *poly,
    int8_t base,
    char **out_str,
    size_t *out_len
);
CHERT_API ChertStatus chert_polynomial_integer_add(
    const ChertPolynomialInteger *a,
    const ChertPolynomialInteger *b,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_sub(
    const ChertPolynomialInteger *a,
    const ChertPolynomialInteger *b,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_neg(
    const ChertPolynomialInteger *a,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_scale(
    const ChertPolynomialInteger *a,
    const ChertInteger *scalar,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_div_exact_scalar(
    const ChertPolynomialInteger *a,
    const ChertInteger *divisor,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_mul(
    const ChertPolynomialInteger *a,
    const ChertPolynomialInteger *b,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_mul_low(
    const ChertPolynomialInteger *a,
    const ChertPolynomialInteger *b,
    size_t order,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_shift_left(
    const ChertPolynomialInteger *poly,
    size_t k,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_shift_right(
    const ChertPolynomialInteger *poly,
    size_t k,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_truncate(
    const ChertPolynomialInteger *poly,
    size_t n,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_reverse(
    const ChertPolynomialInteger *poly,
    size_t n,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_pow(
    const ChertPolynomialInteger *poly,
    uint64_t exp,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_div_exact(
    const ChertPolynomialInteger *a,
    const ChertPolynomialInteger *b,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_pseudo_divrem(
    const ChertPolynomialInteger *a,
    const ChertPolynomialInteger *b,
    ChertPolynomialInteger **out_q,
    ChertPolynomialInteger **out_r
);
CHERT_API ChertStatus chert_polynomial_integer_derivative(
    const ChertPolynomialInteger *poly,
    size_t order,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_compose(
    const ChertPolynomialInteger *p,
    const ChertPolynomialInteger *q,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_taylor_shift(
    const ChertPolynomialInteger *poly,
    const ChertInteger *c,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_eval(
    const ChertPolynomialInteger *poly,
    const ChertInteger *x,
    ChertInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_eval_f64(
    const ChertPolynomialInteger *poly,
    double x,
    double *out
);
CHERT_API ChertStatus chert_polynomial_integer_gcd(
    const ChertPolynomialInteger *a,
    const ChertPolynomialInteger *b,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_lcm(
    const ChertPolynomialInteger *a,
    const ChertPolynomialInteger *b,
    ChertPolynomialInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_resultant(
    const ChertPolynomialInteger *a,
    const ChertPolynomialInteger *b,
    ChertInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_discriminant(
    const ChertPolynomialInteger *poly,
    ChertInteger **out
);
CHERT_API ChertStatus chert_polynomial_integer_is_squarefree(
    const ChertPolynomialInteger *poly,
    bool *out_is_sqf
);
CHERT_API ChertStatus chert_polynomial_integer_squarefree(
    const ChertPolynomialInteger *poly,
    ChertPolynomialFactorization **out
);
CHERT_API ChertStatus chert_polynomial_integer_factor(
    const ChertPolynomialInteger *poly,
    ChertPolynomialFactorization **out
);

/* ---- Layer 1: PolynomialRational & Power Series ---- */
CHERT_API ChertStatus chert_polynomial_rational_from_i64(
    const int64_t *coeffs,
    size_t len,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_from_rationals(
    const ChertRational *const *coeffs,
    size_t len,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_from_intpoly_den(
    const ChertPolynomialInteger *num,
    const ChertInteger *den,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_clone(
    const ChertPolynomialRational *poly,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_from_wire(
    const uint8_t *buf,
    size_t len,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_to_wire(
    const ChertPolynomialRational *poly,
    uint8_t **out_buf,
    size_t *out_len
);
CHERT_API void chert_polynomial_rational_destroy(ChertPolynomialRational *poly);
CHERT_API int64_t chert_polynomial_rational_degree(const ChertPolynomialRational *poly);
CHERT_API size_t chert_polynomial_rational_len(const ChertPolynomialRational *poly);
CHERT_API bool chert_polynomial_rational_is_zero(const ChertPolynomialRational *poly);
CHERT_API bool chert_polynomial_rational_is_one(const ChertPolynomialRational *poly);
CHERT_API bool chert_polynomial_rational_is_monic(const ChertPolynomialRational *poly);
CHERT_API bool chert_polynomial_rational_eql(const ChertPolynomialRational *a, const ChertPolynomialRational *b);
CHERT_API uint64_t chert_polynomial_rational_hash(const ChertPolynomialRational *poly);
CHERT_API ChertStatus chert_polynomial_rational_coeff(
    const ChertPolynomialRational *poly,
    size_t index,
    ChertRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_coeff_f64(
    const ChertPolynomialRational *poly,
    size_t index,
    double *out
);
CHERT_API ChertStatus chert_polynomial_rational_leading_coeff(
    const ChertPolynomialRational *poly,
    ChertRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_make_monic(
    const ChertPolynomialRational *poly,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_to_str(
    const ChertPolynomialRational *poly,
    int8_t base,
    char **out_str,
    size_t *out_len
);
CHERT_API ChertStatus chert_polynomial_rational_add(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_sub(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_neg(
    const ChertPolynomialRational *a,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_scale(
    const ChertPolynomialRational *a,
    const ChertRational *scalar,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_mul(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_mul_low(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_shift_left(
    const ChertPolynomialRational *poly,
    size_t k,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_shift_right(
    const ChertPolynomialRational *poly,
    size_t k,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_truncate(
    const ChertPolynomialRational *poly,
    size_t n,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_reverse(
    const ChertPolynomialRational *poly,
    size_t n,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_pow(
    const ChertPolynomialRational *poly,
    uint64_t exp,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_divrem(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    ChertPolynomialRational **out_q,
    ChertPolynomialRational **out_r
);
CHERT_API ChertStatus chert_polynomial_rational_div_exact(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_gcd(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_lcm(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_gcd_ext(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    ChertPolynomialRational **out_g,
    ChertPolynomialRational **out_s,
    ChertPolynomialRational **out_t
);
CHERT_API ChertStatus chert_polynomial_rational_resultant(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    ChertRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_derivative(
    const ChertPolynomialRational *poly,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_derivative_order(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_integral(
    const ChertPolynomialRational *poly,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_compose(
    const ChertPolynomialRational *p,
    const ChertPolynomialRational *q,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_taylor_shift(
    const ChertPolynomialRational *poly,
    const ChertRational *c,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_eval(
    const ChertPolynomialRational *poly,
    const ChertRational *x,
    ChertRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_eval_f64(
    const ChertPolynomialRational *poly,
    double x,
    double *out
);
CHERT_API ChertStatus chert_polynomial_rational_is_squarefree(
    const ChertPolynomialRational *poly,
    bool *out_is_sqf
);
CHERT_API ChertStatus chert_polynomial_rational_squarefree(
    const ChertPolynomialRational *poly,
    ChertPolynomialFactorization **out
);
CHERT_API ChertStatus chert_polynomial_rational_factor(
    const ChertPolynomialRational *poly,
    ChertPolynomialFactorization **out
);
CHERT_API ChertStatus chert_polynomial_rational_inv_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_div_series(
    const ChertPolynomialRational *a,
    const ChertPolynomialRational *b,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_exp_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_log_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_sqrt_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_pow_series_q(
    const ChertPolynomialRational *poly,
    int64_t num_exp,
    uint64_t den_exp,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_sin_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_cos_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_tan_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_asin_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_atan_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_sinh_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_cosh_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_tanh_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_compose_series(
    const ChertPolynomialRational *p,
    const ChertPolynomialRational *q,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_revert_series(
    const ChertPolynomialRational *poly,
    size_t order,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_polynomial_rational_legendre_p(size_t n, ChertPolynomialRational **out);
CHERT_API ChertStatus chert_polynomial_rational_chebyshev_t(size_t n, ChertPolynomialRational **out);
CHERT_API ChertStatus chert_polynomial_rational_chebyshev_u(size_t n, ChertPolynomialRational **out);
CHERT_API ChertStatus chert_polynomial_rational_hermite_h(size_t n, ChertPolynomialRational **out);
CHERT_API ChertStatus chert_polynomial_rational_laguerre_l(size_t n, ChertPolynomialRational **out);

/* ---- PolynomialFactorization inspection ---- */
CHERT_API ChertStatus chert_polynomial_factorization_content(
    const ChertPolynomialFactorization *fac,
    ChertRational **out_content
);
CHERT_API size_t chert_polynomial_factorization_count(const ChertPolynomialFactorization *fac);
CHERT_API ChertStatus chert_polynomial_factorization_get(
    const ChertPolynomialFactorization *fac,
    size_t index,
    ChertPolynomialInteger **out_poly,
    uint32_t *out_exp
);
CHERT_API void chert_polynomial_factorization_destroy(ChertPolynomialFactorization *fac);

/* ---- Layer 2: MultivariatePolynomialInteger & Rational ---- */
CHERT_API ChertStatus chert_multivariate_polynomial_integer_from_i64(
    uint32_t nvars,
    ChertMonomialOrder order,
    const int64_t *coeffs,
    const uint32_t *exps,
    size_t nterms,
    ChertMultivariatePolynomialInteger **out
);
CHERT_API ChertStatus chert_multivariate_polynomial_integer_from_wire(
    const uint8_t *buf,
    size_t len,
    ChertMultivariatePolynomialInteger **out
);
CHERT_API ChertStatus chert_multivariate_polynomial_integer_to_wire(
    const ChertMultivariatePolynomialInteger *poly,
    uint8_t **out_buf,
    size_t *out_len
);
CHERT_API void chert_multivariate_polynomial_integer_destroy(ChertMultivariatePolynomialInteger *poly);
CHERT_API size_t chert_multivariate_polynomial_integer_len(const ChertMultivariatePolynomialInteger *poly);
CHERT_API ChertStatus chert_multivariate_polynomial_integer_add(
    const ChertMultivariatePolynomialInteger *a,
    const ChertMultivariatePolynomialInteger *b,
    ChertMultivariatePolynomialInteger **out
);
CHERT_API ChertStatus chert_multivariate_polynomial_integer_mul(
    const ChertMultivariatePolynomialInteger *a,
    const ChertMultivariatePolynomialInteger *b,
    ChertMultivariatePolynomialInteger **out
);
CHERT_API ChertStatus chert_multivariate_polynomial_integer_div_exact(
    const ChertMultivariatePolynomialInteger *a,
    const ChertMultivariatePolynomialInteger *b,
    ChertMultivariatePolynomialInteger **out
);
CHERT_API ChertStatus chert_multivariate_polynomial_integer_gcd(
    const ChertMultivariatePolynomialInteger *a,
    const ChertMultivariatePolynomialInteger *b,
    ChertMultivariatePolynomialInteger **out
);

/* ---- Layer 3: MatrixRational ---- */
CHERT_API ChertStatus chert_matrix_rational_from_i64(
    size_t rows,
    size_t cols,
    const int64_t *entries,
    ChertMatrixRational **out
);
CHERT_API ChertStatus chert_matrix_rational_from_wire(
    const uint8_t *buf,
    size_t len,
    ChertMatrixRational **out
);
CHERT_API ChertStatus chert_matrix_rational_to_wire(
    const ChertMatrixRational *mat,
    uint8_t **out_buf,
    size_t *out_len
);
CHERT_API void chert_matrix_rational_destroy(ChertMatrixRational *mat);
CHERT_API size_t chert_matrix_rational_rows(const ChertMatrixRational *mat);
CHERT_API size_t chert_matrix_rational_cols(const ChertMatrixRational *mat);
CHERT_API ChertStatus chert_matrix_rational_mul(
    const ChertMatrixRational *a,
    const ChertMatrixRational *b,
    ChertMatrixRational **out
);
CHERT_API ChertStatus chert_matrix_rational_det(
    const ChertMatrixRational *mat,
    ChertRational **out
);
CHERT_API ChertStatus chert_matrix_rational_rref(
    const ChertMatrixRational *mat,
    ChertMatrixRational **out_rref,
    size_t *out_rank
);
CHERT_API ChertStatus chert_matrix_rational_inv(
    const ChertMatrixRational *mat,
    ChertMatrixRational **out
);
CHERT_API ChertStatus chert_matrix_rational_charpoly(
    const ChertMatrixRational *mat,
    ChertPolynomialRational **out
);
CHERT_API ChertStatus chert_matrix_rational_solve(
    const ChertMatrixRational *a,
    const ChertMatrixRational *rhs,
    ChertMatrixSolveResult **out
);

/* ---- MatrixSolveResult inspection ---- */
CHERT_API ChertSolveKind chert_matrix_solve_result_kind(const ChertMatrixSolveResult *res);
CHERT_API ChertStatus chert_matrix_solve_result_particular(
    const ChertMatrixSolveResult *res,
    ChertMatrixRational **out
);
CHERT_API ChertStatus chert_matrix_solve_result_nullspace(
    const ChertMatrixSolveResult *res,
    ChertMatrixRational **out
);
CHERT_API void chert_matrix_solve_result_destroy(ChertMatrixSolveResult *res);

/* ---- M4: Real Root Isolation ---- */
CHERT_API ChertStatus chert_polynomial_integer_count_real_roots(
    const ChertPolynomialInteger *poly,
    size_t *out_count
);
CHERT_API ChertStatus chert_polynomial_integer_isolate_real_roots(
    const ChertPolynomialInteger *poly,
    ChertRealRoots **out
);
CHERT_API size_t chert_real_roots_count(const ChertRealRoots *roots);
CHERT_API ChertStatus chert_real_roots_get(
    const ChertRealRoots *roots,
    size_t index,
    ChertRational **out_lower,
    ChertRational **out_upper,
    uint32_t *out_multiplicity
);
CHERT_API void chert_real_roots_destroy(ChertRealRoots *roots);

/* ---- M4: Partial Fractions & Rational Function Integration ---- */
CHERT_API ChertStatus chert_polynomial_rational_partial_fractions(
    const ChertPolynomialRational *num,
    const ChertPolynomialRational *den,
    ChertPartialFractions **out
);
CHERT_API ChertStatus chert_partial_fractions_poly(
    const ChertPartialFractions *pf,
    ChertPolynomialRational **out_poly
);
CHERT_API size_t chert_partial_fractions_count(const ChertPartialFractions *pf);
CHERT_API ChertStatus chert_partial_fractions_get(
    const ChertPartialFractions *pf,
    size_t index,
    ChertPolynomialRational **out_num,
    ChertPolynomialInteger **out_base,
    uint32_t *out_exp
);
CHERT_API void chert_partial_fractions_destroy(ChertPartialFractions *pf);

CHERT_API ChertStatus chert_polynomial_rational_integrate(
    const ChertPolynomialRational *num,
    const ChertPolynomialRational *den,
    ChertRationalIntegral **out
);
CHERT_API ChertStatus chert_rational_integral_poly(
    const ChertRationalIntegral *integ,
    ChertPolynomialRational **out_poly
);
CHERT_API ChertStatus chert_rational_integral_rat(
    const ChertRationalIntegral *integ,
    ChertPolynomialRational **out_num,
    ChertPolynomialRational **out_den
);
CHERT_API size_t chert_rational_integral_log_count(const ChertRationalIntegral *integ);
CHERT_API ChertStatus chert_rational_integral_log_get(
    const ChertRationalIntegral *integ,
    size_t index,
    ChertPolynomialInteger **out_residue_poly,
    ChertMultivariatePolynomialRational **out_arg_poly
);
CHERT_API void chert_rational_integral_destroy(ChertRationalIntegral *integ);

/* ---- M4: Multivariate Factorization ---- */
CHERT_API ChertStatus chert_multivariate_polynomial_integer_factor(
    const ChertMultivariatePolynomialInteger *poly,
    ChertMultivariateFactorization **out
);
CHERT_API ChertStatus chert_multivariate_factorization_content(
    const ChertMultivariateFactorization *fac,
    ChertRational **out_content
);
CHERT_API size_t chert_multivariate_factorization_count(const ChertMultivariateFactorization *fac);
CHERT_API ChertStatus chert_multivariate_factorization_get(
    const ChertMultivariateFactorization *fac,
    size_t index,
    ChertMultivariatePolynomialInteger **out_poly,
    uint32_t *out_exp
);
CHERT_API void chert_multivariate_factorization_destroy(ChertMultivariateFactorization *fac);

/* ---- M4: MultivariatePolynomialRational & Groebner Bases ---- */
CHERT_API ChertStatus chert_multivariate_polynomial_rational_from_i64(
    uint32_t nvars,
    ChertMonomialOrder order,
    const int64_t *coeffs,
    const uint32_t *exps,
    size_t nterms,
    ChertMultivariatePolynomialRational **out
);
CHERT_API ChertStatus chert_multivariate_polynomial_rational_from_wire(
    const uint8_t *buf,
    size_t len,
    ChertMultivariatePolynomialRational **out
);
CHERT_API ChertStatus chert_multivariate_polynomial_rational_to_wire(
    const ChertMultivariatePolynomialRational *poly,
    uint8_t **out_buf,
    size_t *out_len
);
CHERT_API void chert_multivariate_polynomial_rational_destroy(ChertMultivariatePolynomialRational *poly);
CHERT_API size_t chert_multivariate_polynomial_rational_len(const ChertMultivariatePolynomialRational *poly);
CHERT_API ChertStatus chert_multivariate_polynomial_rational_groebner_basis(
    const ChertMultivariatePolynomialRational *const *gens,
    size_t ngens,
    ChertGroebnerBasis **out
);
CHERT_API ChertStatus chert_multivariate_polynomial_rational_normal_form(
    const ChertMultivariatePolynomialRational *poly,
    const ChertGroebnerBasis *basis,
    ChertMultivariatePolynomialRational **out
);
CHERT_API size_t chert_groebner_basis_count(const ChertGroebnerBasis *basis);
CHERT_API ChertStatus chert_groebner_basis_get(
    const ChertGroebnerBasis *basis,
    size_t index,
    ChertMultivariatePolynomialRational **out_poly
);
CHERT_API void chert_groebner_basis_destroy(ChertGroebnerBasis *basis);

#ifdef __cplusplus
}
#endif

#endif /* CHERT_H */
