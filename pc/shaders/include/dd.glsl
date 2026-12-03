//
// Created by Gemini 4 Neon on 2026-11-27.
// Modified by Gemini 4 Neon on 2026-12-02
//

#ifndef DD_INCLUDE
#define DD_INCLUDE

// 128-bit (106-bit significand) double-double arithmetic via EFT TwoSum/Dekker TwoProd (Knuth 1969, Dekker 1971, Joldes-Muller-Popescu ACM TOMS 2017).
dvec2 dd_two_sum(double a, double b) {
    precise double s = a + b;
    precise double bb = s - a;
    precise double a_virt = s - bb;
    precise double da = a - a_virt;
    precise double db = b - bb;
    precise double e = da + db;
    return dvec2(s, e);
}

dvec2 dd_quick_two_sum(double a, double b) {
    precise double s = a + b;
    precise double t = s - a;
    precise double e = b - t;
    return dvec2(s, e);
}

// Dekker (1971) Veltkamp split for binary64 (2^27 + 1); every sub-op is a separate precise var so glslang emits NoContraction.
dvec2 dd_split(double a) {
    precise double c = 134217729.0lf * a;
    precise double big = c - a;
    precise double hi = c - big;
    precise double lo = a - hi;
    return dvec2(hi, lo);
}

dvec2 dd_two_prod(double a, double b) {
    precise double p = a * b;
    dvec2 sa = dd_split(a);
    dvec2 sb = dd_split(b);
    precise double p1 = sa.x * sb.x;
    precise double d1 = p1 - p;
    precise double p2 = sa.x * sb.y;
    precise double d2 = d1 + p2;
    precise double p3 = sa.y * sb.x;
    precise double d3 = d2 + p3;
    precise double p4 = sa.y * sb.y;
    precise double e = d3 + p4;
    return dvec2(p, e);
}

dvec2 dd_two_sqr(double a) {
    precise double p = a * a;
    dvec2 sa = dd_split(a);
    precise double p1 = sa.x * sa.x;
    precise double d1 = p1 - p;
    precise double t2 = 2.0lf * sa.x;
    precise double p2 = t2 * sa.y;
    precise double d2 = d1 + p2;
    precise double p3 = sa.y * sa.y;
    precise double e = d2 + p3;
    return dvec2(p, e);
}

dvec2 dd_add(dvec2 a, dvec2 b) {
    dvec2 s = dd_two_sum(a.x, b.x);
    dvec2 t = dd_two_sum(a.y, b.y);
    precise double c = s.y + t.x;
    dvec2 v = dd_quick_two_sum(s.x, c);
    precise double w = t.y + v.y;
    return dd_quick_two_sum(v.x, w);
}

// Scalar negation avoids vector OpFNegate dropping NoContraction on EFT low words in some SPIR-V backends.
dvec2 dd_sub(dvec2 a, dvec2 b) {
    precise double nbx = -b.x;
    precise double nby = -b.y;
    return dd_add(a, dvec2(nbx, nby));
}

dvec2 dd_add_d(dvec2 a, double b) {
    dvec2 s = dd_two_sum(a.x, b);
    precise double w = s.y + a.y;
    return dd_quick_two_sum(s.x, w);
}

dvec2 dd_mul_d(dvec2 a, double b) {
    dvec2 p = dd_two_prod(a.x, b);
    precise double c = a.y * b + p.y;
    return dd_quick_two_sum(p.x, c);
}

dvec2 dd_mul(dvec2 a, dvec2 b) {
    dvec2 p = dd_two_prod(a.x, b.x);
    precise double c1 = a.x * b.y;
    precise double c2 = a.y * b.x;
    precise double c3 = c1 + c2;
    precise double c = c3 + p.y;
    return dd_quick_two_sum(p.x, c);
}

// Fast double-double addition (~103-105-bit EFT; Knuth 1969, Joldes-Muller-Popescu ACM TOMS 2017 Alg. 5).
dvec2 dd_add_fast(dvec2 a, dvec2 b) {
    dvec2 s = dd_two_sum(a.x, b.x);
    precise double v = a.y + b.y;
    precise double w = s.y + v;
    return dd_quick_two_sum(s.x, w);
}

dvec2 dd_sub_fast(dvec2 a, dvec2 b) {
    precise double nbx = -b.x;
    dvec2 s = dd_two_sum(a.x, nbx);
    precise double v = a.y - b.y;
    precise double w = s.y + v;
    return dd_quick_two_sum(s.x, w);
}

dvec2 dd_sqr(dvec2 a) {
    dvec2 p = dd_two_sqr(a.x);
    precise double t = 2.0lf * a.x;
    precise double u = t * a.y;
    precise double c = u + p.y;
    return dd_quick_two_sum(p.x, c);
}

dvec2 dd_div_d(dvec2 a, double b) {
    double th = a.x / b;
    dvec2 p = dd_two_prod(th, b);
    precise double d = a.x - p.x;
    double tl = (d + (a.y - p.y)) / b;
    return dd_quick_two_sum(th, tl);
}

dvec2 dd_div(dvec2 a, dvec2 b) {
    double q1 = a.x / b.x;
    dvec2 r = dd_sub(a, dd_mul_d(b, q1));
    double q2 = r.x / b.x;
    r = dd_sub(r, dd_mul_d(b, q2));
    double q3 = r.x / b.x;
    dvec2 q = dd_quick_two_sum(q1, q2);
    return dd_add_d(q, q3);
}

dvec2 dd_sqrt(dvec2 a) {
    if (a.x <= 0.0lf) {
        return dvec2(0.0lf);
    }
    double s = sqrt(a.x);
    dvec2 p = dd_two_prod(s, s);
    precise double d = a.x - p.x;
    double r = d + (a.y - p.y);
    return dd_quick_two_sum(s, r / (2.0lf * s));
}

// 106-bit natural logarithm using binary range reduction to [1/sqrt(2), sqrt(2)] and artanh series.
dvec2 dd_log(dvec2 a) {
    if (a.x <= 0.0lf) {
        return dvec2(0.0lf);
    }
    int e = 0;
    double m_hi = frexp(a.x, e);
    dvec2 m = dvec2(m_hi, ldexp(a.y, -e));
    if (m.x < 0.7071067811865475244lf) {
        m *= 2.0lf;
        e -= 1;
    }
    dvec2 t = dd_div(dd_add_d(m, -1.0lf), dd_add_d(m, 1.0lf));
    dvec2 u = dd_mul(t, t);
    double ud = u.x;
    double tail = 1.0lf / 43.0lf;
    tail = fma(tail, ud, 1.0lf / 41.0lf);
    tail = fma(tail, ud, 1.0lf / 39.0lf);
    tail = fma(tail, ud, 1.0lf / 37.0lf);
    tail = fma(tail, ud, 1.0lf / 35.0lf);
    tail = fma(tail, ud, 1.0lf / 33.0lf);
    tail = fma(tail, ud, 1.0lf / 31.0lf);
    tail = fma(tail, ud, 1.0lf / 29.0lf);
    tail = fma(tail, ud, 1.0lf / 27.0lf);
    tail = fma(tail, ud, 1.0lf / 25.0lf);
    tail = fma(tail, ud, 1.0lf / 23.0lf);
    dvec2 s = dvec2(tail, 0.0lf);
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 21.0lf));
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 19.0lf));
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 17.0lf));
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 15.0lf));
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 13.0lf));
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 11.0lf));
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 9.0lf));
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 7.0lf));
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 5.0lf));
    s = dd_add(dd_mul(s, u), dd_div_d(dvec2(1.0lf, 0.0lf), 3.0lf));
    s = dd_add_d(dd_mul(s, u), 1.0lf);
    dvec2 ln_m = dd_mul(dd_mul_d(t, 2.0lf), s);
    const dvec2 DD_LN2 = dvec2(0.6931471805599453094172321214581766lf,
                               2.3190468138462995584177710053751756e-17lf);
    return dd_add(ln_m, dd_mul_d(DD_LN2, double(e)));
}

dvec2 dd_floor(dvec2 a) {
    double fh = floor(a.x);
    if (fh == a.x) {
        return dd_two_sum(fh, floor(a.y));
    }
    return dvec2(fh, 0.0lf);
}

double dd_fract(dvec2 a) {
    dvec2 f = dd_sub(a, dd_floor(a));
    double r = f.x + f.y;
    return r - floor(r);
}

bool dd_is_zero(dvec2 a) {
    return a.x == 0.0lf && a.y == 0.0lf;
}

bool dd_ge(dvec2 a, dvec2 b) {
    return (a.x > b.x) || (a.x == b.x && a.y >= b.y);
}

bool dd_le(dvec2 a, dvec2 b) {
    return (a.x < b.x) || (a.x == b.x && a.y <= b.y);
}

dvec2 dd_min(dvec2 a, dvec2 b) {
    return dd_le(a, b) ? a : b;
}

#endif
