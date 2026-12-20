#include "strata/kernels/cvec.hpp"
#include <cmath>

namespace strata::kernels {
namespace {
Cvec cv;
std::vector<float> directions, scales;
alignas(16384) int flag_page[4096]{};
int& enabled = flag_page[0];
}
const Cvec& cvec() { return cv; }
bool cvec_upload(const std::vector<float>& dir, const std::vector<float>& s, int mode, int first,
                 int last, int64_t n, int64_t hc, std::string& err) {
    if (cv.loaded() || n <= 0 || hc <= 0 || first < 1 || last < first || size_t(last) >= s.size()
        || dir.size() != s.size()*n || (mode != 0 && mode != 1)) {
        err = "Metal: invalid or duplicate control-vector upload";
        return false;
    }
    for (float a : s) if (!std::isfinite(a)) { err = "nonfinite control-vector scale"; return false; }
    directions = dir;
    scales = s;
    enabled = 1;
    cv.dir = directions.data();
    cv.s = scales.data();
    cv.on = &enabled;
    cv.first = first;
    cv.last = last;
    cv.mode = mode;
    cv.n_embd = n;
    cv.hc = hc;
    for (float a : s) cv.steered.push_back(a != 0.f);
    return true;
}
bool cvec_replicate(std::string&) { return true; }
bool cvec_tables(const float** d, const float** s, const int** on) {
    if (!cv.loaded()) return false;
    *d = cv.dir; *s = cv.s; *on = cv.on;
    return true;
}
bool cvec_enabled() { return cv.loaded() && enabled; }
void cvec_set_enabled(bool on) { enabled = on; }
}
