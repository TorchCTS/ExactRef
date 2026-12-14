/* rootsum.c: classes of square roots (proofs/foundations.md, Sums of square roots).

   Positive dyadics v and v' are in one class where v v' is the square of a rational (then of a dyadic), and then
   sqrt(v') = sqrt(v_0 v') sqrt(v_0) / v_0 for the class's first value v_0: a sum of rational multiples of roots is a
   rational multiple of sqrt(v_0) per class. Roots of different classes are linearly independent over the rationals,
   and at most one class has a rational root, so such a sum is 0 exactly where every class's coefficient is 0, a single
   root where one is not, and irrational otherwise. Users: normalize.c (the weight's gradient) and cholesky.c (the
   backward). */
#include <stdlib.h>
#include <string.h>

#include "exactref.h"

/* The square root of x y for positive dyadics, where it is a dyadic: *square says whether. */
static int exact_root_of_product(dyad *s, int *square, const dyad *x, const dyad *y) {
    dyad pr;
    bigint odd, r;
    dyad_init(&pr);
    big_init(&odd);
    big_init(&r);
    int rc = dyad_mul_exact(&pr, x, y);
    *square = 0;
    if (!rc) {
        int64_t tz = big_trailing(&pr.m), e = pr.e + tz;
        if (!(e & 1) && !(rc = big_shr(&odd, &pr.m, tz, 0)) && !(rc = big_isqrt(&r, square, &odd)) && *square) rc = dyad_from_big(s, &r, e / 2);
    }
    dyad_free(&pr);
    big_free(&odd);
    big_free(&r);
    return rc;
}

/* What a product with x must share for the product to be a square: the parity of x's exponent and its odd part
   modulo 8 (an odd square is 1 modulo 8, so two odd parts with a square product agree modulo 8). */
static int square_key(const dyad *x) {
    int64_t tz = big_trailing(&x->m);
    return (int)((x->e + tz) & 1) | big_bit(&x->m, tz + 1) << 1 | big_bit(&x->m, tz + 2) << 2;
}

void rootclasses_init(rootclasses *x) { memset(x, 0, sizeof *x); }

void rootclasses_free(rootclasses *x) {
    for (size_t i = 0; i < x->cap; i++) {
        dyad_free(&x->v[i]);
        dyad_free(&x->root[i]);
    }
    free(x->cls);
    free(x->rep);
    free(x->key);
    free(x->v);
    free(x->root);
    memset(x, 0, sizeof *x);
}

/* Room for want values. Dyads are never moved by realloc (a bigint's storage may be inside it): new arrays take deep
   copies of the old values. */
static int reserve(rootclasses *x, size_t want) {
    if (want <= x->cap) return 0;
    size_t cap = x->cap ? 2 * x->cap : 8;
    if (cap < want) cap = want;
    size_t *cls = malloc(cap * sizeof *cls), *rep = malloc(cap * sizeof *rep);
    int *key = malloc(cap * sizeof *key);
    dyad *v = malloc(cap * sizeof *v), *root = malloc(cap * sizeof *root);
    if (!cls || !rep || !key || !v || !root) {
        free(cls);
        free(rep);
        free(key);
        free(v);
        free(root);
        return EXACTREF_NOMEM;
    }
    int rc = 0;
    for (size_t i = 0; i < cap; i++) {
        dyad_init(&v[i]);
        dyad_init(&root[i]);
    }
    for (size_t i = 0; !rc && i < x->count; i++) {
        cls[i] = x->cls[i], key[i] = x->key[i];
        if (!(rc = dyad_copy(&v[i], &x->v[i]))) rc = dyad_copy(&root[i], &x->root[i]);
    }
    for (size_t q = 0; q < x->classes; q++) rep[q] = x->rep[q];
    if (rc) {
        for (size_t i = 0; i < cap; i++) {
            dyad_free(&v[i]);
            dyad_free(&root[i]);
        }
        free(cls);
        free(rep);
        free(key);
        free(v);
        free(root);
        return rc;
    }
    size_t count = x->count, classes = x->classes;
    rootclasses_free(x);
    x->cls = cls, x->rep = rep, x->key = key, x->v = v, x->root = root;
    x->cap = cap, x->count = count, x->classes = classes;
    return 0;
}

/* Adds the positive dyadic v as value x->count (its class in *cls): a new class where no class's first value has a
   square product with it, else that class with root sqrt(v_0 v). */
int rootclasses_add(rootclasses *x, size_t *cls, const dyad *v) {
    int rc = reserve(x, x->count + 1);
    if (rc) return rc;
    size_t d = x->count;
    int key = square_key(v), square = 0;
    size_t q = 0;
    for (; q < x->classes; q++) {
        if (x->key[x->rep[q]] != key) continue;
        if ((rc = exact_root_of_product(&x->root[d], &square, &x->v[x->rep[q]], v)) || square) break;
    }
    if (rc) return rc;
    if (!square) {
        x->rep[x->classes] = d;
        q = x->classes++;
        rc = dyad_copy(&x->root[d], v);
    }
    if (!rc) rc = dyad_copy(&x->v[d], v);
    if (rc) return rc;
    x->key[d] = key;
    x->cls[d] = q;
    x->count++;
    *cls = q;
    return 0;
}
