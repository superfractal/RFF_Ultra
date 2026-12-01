//
// Created by Gemini 4 Neon on 2026-11-27.
//

#ifndef DD_INCLUDE
#define DD_INCLUDE

// 128-bit (106-bit significand) double-double arithmetic via EFT TwoSum/TwoProd (Knuth 1969, Dekker 1971, Joldes-Muller-Popescu ACM TOMS 2017).
dvec2 dd_two_sum(double a, double b) {
    precise double s = a + b;
    precise double bb = s - a;
    precise double e = (a - (s - bb)) + (b - bb);
    return dvec2(s, e);
}

dvec2 dd_quick_two_sum(double a, double b) {
    precise double s = a + b;
    precise double e = b - (s - a);
    return dvec2(s, e);
}

dvec2 dd_two_prod(double a, double b) {
    precise double p = a * b;
    precise double e = fma(a, b, -p);
    return dvec2(p, e);
}

dvec2 dd_add(dvec2 a, dvec2 b) {
    dvec2 s = dd_two_sum(a.x, b.x);
    dvec2 t = dd_two_sum(a.y, b.y);
    double c = s.y + t.x;
    dvec2 v = dd_quick_two_sum(s.x, c);
    double w = t.y + v.y;
    return dd_quick_two_sum(v.x, w);
}

dvec2 dd_sub(dvec2 a, dvec2 b) {
    return dd_add(a, -b);
}

dvec2 dd_add_d(dvec2 a, double b) {
    dvec2 s = dd_two_sum(a.x, b);
    return dd_quick_two_sum(s.x, s.y + a.y);
}

dvec2 dd_mul_d(dvec2 a, double b) {
    dvec2 p = dd_two_prod(a.x, b);
    return dd_quick_two_sum(p.x, fma(a.y, b, p.y));
}

dvec2 dd_mul(dvec2 a, dvec2 b) {
    dvec2 p = dd_two_prod(a.x, b.x);
    double c = fma(a.x, b.y, a.y * b.x) + p.y;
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
