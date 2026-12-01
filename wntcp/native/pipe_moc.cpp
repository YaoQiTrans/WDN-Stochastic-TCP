// Steady-friction TSNet characteristics for a pipe-only network with fixed-head
// reservoirs.
#include <algorithm>
#include <cmath>
#include <vector>

#ifdef _WIN32
#define EXPORT extern "C" __declspec(dllexport)
#else
#define EXPORT extern "C"
#endif

// Pipe data: g/a, a/g, area, f*dt/(2D), slope. Endpoints are start, end per
// pipe.
EXPORT int histories(int pipes, int junctions, int steps, double dt, int event,
                     const int *offsets, const int *nodes,
                     const int *neighbor_offsets, const int *neighbors,
                     const int *representative, const double *props,
                     const double *elevation, const double *demand,
                     const double *burst, const double *initial_h,
                     const double *initial_v, double *history) {
  const int cells = offsets[pipes], ends = 2 * pipes;
  std::vector<double> h(initial_h, initial_h + cells),
      v(initial_v, initial_v + cells);
  std::vector<double> hn(cells), vn(cells), ch(ends), flux(ends), weight(ends),
      others_weight(ends);
  for (int e = 0; e < ends; ++e) {
    const double *p = props + 5 * (e / 2);
    weight[e] = p[0] * p[2];
  }
  for (int e = 0; e < ends; ++e)
    for (int k = neighbor_offsets[e]; k < neighbor_offsets[e + 1]; ++k)
      others_weight[e] += weight[neighbors[k]];
  for (int n = 0; n < junctions; ++n) {
    int e = representative[n],
        i = e % 2 ? offsets[e / 2 + 1] - 1 : offsets[e / 2];
    history[n * steps] = h[i];
  }
  int invalid = 0;
  for (int t = 1; t < steps; ++t) {
    for (int j = 0; j < pipes; ++j) {
      const double *p = props + 5 * j;
      const double ga = p[0], slope = p[4], drag = p[3], gdt = ga * dt;
      int left = offsets[j], right = offsets[j + 1] - 1;
      auto plus = [&](int i) {
        return v[i] + ga * h[i] - drag * v[i] * std::abs(v[i]) +
               gdt * v[i] * slope;
      };
      auto minus = [&](int i) {
        return -v[i] + ga * h[i] + drag * v[i] * std::abs(v[i]) +
               gdt * v[i] * slope;
      };
      for (int i = left + 1; i < right; ++i) {
        double cminus = minus(i + 1);
        hn[i] = (plus(i - 1) + cminus) / (ga + ga);
        vn[i] = -cminus + ga * hn[i];
      }
      ch[2 * j] = minus(left + 1);
      ch[2 * j + 1] = plus(right - 1);
      flux[2 * j] = ch[2 * j] * p[2];
      flux[2 * j + 1] = ch[2 * j + 1] * p[2];
    }
    for (int e = 0; e < ends; ++e) {
      int j = e / 2, start = !(e % 2), n = nodes[e];
      int i = start ? offsets[j] : offsets[j + 1] - 1,
          adjacent = start ? i + 1 : i - 1;
      const double *p = props + 5 * j;
      const double ga = p[0], ag = p[1], vv = v[adjacent], hh = h[adjacent],
                   drag = p[3] * vv * std::abs(vv);
      if (n >= junctions) {
        hn[i] = initial_h[i];
        vn[i] = start ? vv + ga * (hn[i] - hh) - drag
                      : vv - ga * (hn[i] - hh) - drag;
        continue;
      }
      const double k = demand[n] + (event == n ? burst[t] : 0.);
      if (neighbor_offsets[e] == neighbor_offsets[e + 1]) {
        const double b = (start ? -ag : ag) * k / p[2];
        const double c = (start ? ag * vv - ag * drag : -ag * vv + ag * drag) -
                         hh - ga * dt * vv * p[4] + elevation[n];
        double delta = b * b - 4 * c;
        if (delta < -1e-7)
          ++invalid;
        double r =
            (-b + (start ? -1. : 1.) * std::sqrt(std::max(0., delta))) / 2.;
        if ((start ? r : -r) > 1e-7)
          ++invalid;
        hn[i] = r * r + elevation[n];
        vn[i] = start ? vv - ga * hh - drag + ga * hn[i] - ga * dt * vv * p[4]
                      : vv + ga * hh - drag - ga * hn[i] + ga * dt * vv * p[4];
      } else {
        double other = 0;
        for (int m = neighbor_offsets[e]; m < neighbor_offsets[e + 1]; ++m)
          other += flux[neighbors[m]];
        double a = other + flux[e], b = others_weight[e] + weight[e];
        if (a / b < elevation[n] - 1e-7)
          ++invalid;
        double a1 = b * b, b1 = -2 * a * b - k * k,
               c1 = a * a + k * k * elevation[n];
        double delta = b1 * b1 - 4 * a1 * c1;
        if (delta < -1e-7)
          ++invalid;
        hn[i] = (-b1 - std::sqrt(std::max(0., delta))) / (2 * a1);
        vn[i] = start ? -ch[e] + ga * hn[i] : ch[e] - ga * hn[i];
      }
      if (!std::isfinite(hn[i]))
        return -1;
      if (e == representative[n])
        history[n * steps + t] = hn[i];
    }
    h.swap(hn);
    v.swap(vn);
  }
  return invalid;
}

// TSNet detect_cusum with zero drift. Keep its forward/reverse alarm pairing
// and tie rules.
struct Alarm {
  int start, alarm;
};
static std::vector<Alarm> scan(const double *x, int length, int stride,
                               double threshold) {
  double positive = 0, negative = 0;
  int pos_start = 0, neg_start = 0;
  std::vector<Alarm> alarms;
  for (int i = 1; i < length; ++i) {
    double diff = x[i * stride] - x[(i - 1) * stride];
    positive += diff;
    negative -= diff;
    if (positive < 0) {
      positive = 0;
      pos_start = i;
    }
    if (negative < 0) {
      negative = 0;
      neg_start = i;
    }
    if (positive > threshold || negative > threshold) {
      alarms.push_back({positive > threshold ? pos_start : neg_start, i});
      positive = negative = 0;
    }
  }
  return alarms;
}

EXPORT int extract(int junctions, int steps, const double *time,
                   const double *head, double threshold, double earliest,
                   unsigned char *detected, float *amplitude, float *duration) {
  for (int n = 0; n < junctions; ++n) {
    const double *x = head + n * steps;
    auto alarms = scan(x, steps, 1, threshold);
    if (alarms.empty())
      continue;
    auto rev = scan(x + steps - 1, steps, -1, threshold);
    if (rev.empty())
      return -1;
    std::vector<int> ends;
    for (auto i = rev.rbegin(); i != rev.rend(); ++i)
      ends.push_back(steps - 1 - i->start);
    std::stable_sort(alarms.begin(), alarms.end(),
                     [](Alarm a, Alarm b) { return a.start < b.start; });
    alarms.erase(
        std::unique(alarms.begin(), alarms.end(),
                    [](Alarm a, Alarm b) { return a.start == b.start; }),
        alarms.end());
    if (alarms.size() < ends.size()) {
      std::vector<int> selected;
      for (auto a : alarms) {
        auto p = std::find_if(ends.begin(), ends.end(),
                              [&](int k) { return k >= a.alarm; });
        selected.push_back(p == ends.end() ? ends.front() : *p);
      }
      ends.swap(selected);
    } else if (alarms.size() > ends.size()) {
      std::vector<Alarm> selected;
      for (int end : ends) {
        auto p = std::find_if(alarms.rbegin(), alarms.rend(),
                              [&](Alarm a) { return end >= a.alarm; });
        int arg = p == alarms.rend() ? 0 : int(p - alarms.rbegin());
        selected.push_back(arg == 0 ? alarms.back() : alarms[arg - 1]);
      }
      alarms.swap(selected);
    }
    std::vector<int> starts_final, ends_final;
    for (int i = 0; i < int(alarms.size()); ++i) {
      if (i == 0 || ends[i - 1] <= alarms[i].start)
        starts_final.push_back(alarms[i].start);
      if (i + 1 == int(alarms.size()) || ends[i] <= alarms[i + 1].start)
        ends_final.push_back(ends[i]);
    }
    for (int i = 0; i < int(starts_final.size()); ++i) {
      int a = starts_final[i], b = ends_final[i];
      if (time[a] < earliest)
        continue;
      detected[n] = 1;
      amplitude[n] = float(x[b] - x[a]);
      duration[n] = float(time[b] - time[a]);
      break;
    }
  }
  return 0;
}
