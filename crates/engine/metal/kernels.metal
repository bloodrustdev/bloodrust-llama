#include <metal_stdlib>
using namespace metal;
float weight(device const uchar *w, uint i, uint ty) {
  if (ty == 0)
    return ((device const float *)w)[i];
  if (ty == 1)
    return float(((device const half *)w)[i]);
  uint j = i % 256;
  w += ulong(i / 256) * (ty == 12 ? 144 : 210);
  if (ty == 12) {
    uint g = j / 32;
    device const uchar *s = w + 4;
    uint sc = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
    uint mn = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
    uint q = (w[16 + (g / 2) * 32 + j % 32] >> ((g % 2) * 4)) & 15;
    return float(*(device const half *)w) * sc * q -
           float(*(device const half *)(w + 2)) * mn;
  }
  uint h = j / 128, q = (j % 128) / 32, l = j % 32;
  uint lo = (w[h * 64 + (q % 2) * 32 + l] >> (q >= 2 ? 4 : 0)) & 15;
  uint hi = (w[128 + h * 32 + l] >> (2 * q)) & 3;
  return float(*(device const half *)(w + 208)) *
         float(((device const char *)(w + 192))[h * 8 + q * 2 + l / 16]) *
         float(int(lo | (hi << 4)) - 32);
}
kernel void
gemv(device const uchar *w [[buffer(0)]], device const float *x [[buffer(1)]],
     device float *y [[buffer(2)]], constant uint &cols [[buffer(3)]],
     constant uint &ty [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
     uint lane [[thread_index_in_simdgroup]]) {
  ulong stride = ty == 0   ? ulong(cols) * 4
                 : ty == 1 ? ulong(cols) * 2
                           : ulong(cols / 256) * (ty == 12 ? 144 : 210);
  float v = 0;
  for (uint i = lane; i < cols; i += 32)
    v += weight(w + row * stride, i, ty) * x[i];
  v = simd_sum(v);
  if (lane == 0)
    y[row] = v;
}
kernel void transform(device const float *a [[buffer(0)]],
                      device const float *b [[buffer(1)]],
                      device const float *c [[buffer(2)]],
                      device float *out [[buffer(3)]],
                      constant uint *p [[buffer(4)]],
                      constant float *f [[buffer(5)]],
                      uint i [[thread_position_in_grid]]) {
  uint op = p[0], n = p[1];
  if (i >= n)
    return;
  if (op == 0 && n % 32 == 0) {
    float ss = 0;
    for (uint j = i % 32; j < n; j += 32)
      ss += a[j] * a[j];
    ss = simd_sum(ss);
    out[i] = a[i] * rsqrt(ss / n + f[0]) * b[i];
    return;
  }
  if (op == 5 && p[2] % 32 == 0) {
    uint dim = p[2], off = i / dim * dim;
    float ss = 0;
    for (uint j = i % 32; j < dim; j += 32)
      ss += a[off + j] * a[off + j];
    ss = simd_sum(ss);
    out[i] = a[i] * rsqrt(ss / dim + f[0]) * b[i % dim];
    return;
  }
  if (op == 0) {
    float ss = 0;
    for (uint j = 0; j < n; j++)
      ss += a[j] * a[j];
    out[i] = a[i] * rsqrt(ss / n + f[0]) * b[i];
  }
  if (op == 5) {
    uint dim = p[2], off = i / dim * dim;
    float ss = 0;
    for (uint j = 0; j < dim; j++)
      ss += a[off + j] * a[off + j];
    out[i] = a[i] * rsqrt(ss / dim + f[0]) * b[i % dim];
  }
  if (op == 6) {
    float probabilities[128];
    float selected[128];
    float mx = a[0];
    for (uint j = 1; j < n; j++)
      mx = max(mx, a[j]);
    float denominator = 0;
    for (uint j = 0; j < n; j++) {
      probabilities[j] = exp(a[j] - mx);
      denominator += probabilities[j];
    }
    for (uint j = 0; j < n; j++)
      probabilities[j] /= denominator;
    uint rank = 0;
    for (uint j = 0; j < n; j++) {
      uint r = 0;
      for (uint k = 0; k < n; k++)
        if (probabilities[k] > probabilities[j] ||
            (probabilities[k] == probabilities[j] && k < j))
          r++;
      selected[r] = probabilities[j];
      if (j == i)
        rank = r;
    }
    if (rank >= p[2]) {
      out[i] = 0;
      return;
    }
    float total = 0;
    for (uint j = 0; j < p[2]; j++)
      total += selected[j];
    out[i] = probabilities[i] / total;
  }
  if (op == 7)
    out[i] = a[i] + f[0] * b[i];
  if (op == 1)
    out[i] = a[i] + b[i];
  if (op == 2)
    out[i] = a[i] / (1 + exp(-a[i])) * b[i];
  if (op == 3) {
    uint dim = p[2], j = i % dim, off = i - j;
    uint pair = p[4] ? j % (dim / 2) : j / 2;
    uint lo = p[4] ? pair : pair * 2, hi = p[4] ? pair + dim / 2 : pair * 2 + 1;
    float angle = float(p[3]) * pow(f[0], -2.0f * float(pair) / dim);
    float cs = cos(angle), sn = sin(angle);
    out[i] = j == lo ? a[off + lo] * cs - a[off + hi] * sn
                     : a[off + lo] * sn + a[off + hi] * cs;
  }
  if (op == 4) {
    uint dim = p[2], seq = p[3], nh = p[4], nkv = p[5], h = i / dim,
         d = i % dim, kh = h / (nh / nkv);
    float mx = -INFINITY;
    for (uint t = 0; t < seq; t++) {
      float score = 0;
      if (dim % 32 == 0) {
        for (uint j = i % 32; j < dim; j += 32)
          score += a[h * dim + j] * b[(t * nkv + kh) * dim + j];
        score = simd_sum(score);
      } else {
        for (uint j = 0; j < dim; j++)
          score += a[h * dim + j] * b[(t * nkv + kh) * dim + j];
      }
      mx = max(mx, score * f[0]);
    }
    float total = 0, sum = 0;
    for (uint t = 0; t < seq; t++) {
      float score = 0;
      if (dim % 32 == 0) {
        for (uint j = i % 32; j < dim; j += 32)
          score += a[h * dim + j] * b[(t * nkv + kh) * dim + j];
        score = simd_sum(score);
      } else {
        for (uint j = 0; j < dim; j++)
          score += a[h * dim + j] * b[(t * nkv + kh) * dim + j];
      }
      float e = exp(score * f[0] - mx);
      total += e;
      sum += e * c[(t * nkv + kh) * dim + d];
    }
    out[i] = sum / total;
  }
}
