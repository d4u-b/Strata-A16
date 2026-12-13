#include "strata/core/dense_split.hpp"

#if defined(STRATA_HAVE_DENSE_SPLIT)
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <stdexcept>

namespace strata::core {
namespace {

constexpr int kParts = DenseSplit::kMaxMats * DenseSplit::kMaxCards;

/// Where each block of computed rows goes: dst[t * stride + r] = src[t * rows + r].
struct Place {
    int n = 0, T = 0;
    const float* src[kParts];
    float* dst[kParts];
    int rows[kParts], stride[kParts];
    int end[kParts];   // running count of rows * T
};

__global__ void place_rows(const Place p) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= p.end[p.n - 1]) return;
    int k = 0;
    while (i >= p.end[k]) ++k;
    const int j = i - (k > 0 ? p.end[k - 1] : 0);
    const int t = j / p.rows[k], r = j - t * p.rows[k];
    p.dst[k][(size_t) t * (size_t) p.stride[k] + (size_t) r] = p.src[k][j];
}

struct OnDev {
    int prev = -1;
    explicit OnDev(int dev) { if (cudaGetDevice(&prev) != cudaSuccess) prev = -1; (void) cudaSetDevice(dev); }
    ~OnDev() { if (prev >= 0) (void) cudaSetDevice(prev); }
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("dense split: ") + what + ": " + cudaGetErrorString(e));
}

void rows_of(int type, const void* w, const void* xq, void* xil, bool& il_ready, float* y, int n_in, int n_out, int T, cudaStream_t s) {
    using namespace strata::kernels;
    if (xil != nullptr && native_mmvq_il_supported(type, T, n_out)) {
        if (T >= 2 && !il_ready) { native_q8_1_interleave(xq, xil, n_in, T, s); il_ready = true; }
        native_mmvq_il(type, w, xq, xil, y, n_in, n_out, T, s);
    } else {
        native_mmvq(type, w, xq, y, n_in, n_out, T, s);
    }
}

bool peer_access(int from, int to) {
    int can = 0;
    if (cudaDeviceCanAccessPeer(&can, from, to) != cudaSuccess || can == 0) { (void) cudaGetLastError(); return false; }
    const OnDev on(from);
    const cudaError_t e = cudaDeviceEnablePeerAccess(to, 0);
    if (e == cudaSuccess) return true;
    (void) cudaGetLastError();
    return e == cudaErrorPeerAccessAlreadyEnabled;
}

std::mutex& registry_mutex() { static std::mutex m; return m; }
std::string env_of(const char* v) { return v != nullptr ? std::string(v) : std::string(); }

}  // namespace

/// What every user of the same groups shares: the slices on the other cards and the check's verdict.
struct DenseSplit::Shared {
    struct Card { int dev; void* base; };
    std::vector<Card> cards;
    std::vector<std::array<std::array<const void*, kMaxCards>, kMaxMats>> slice;   // [group][matrix][card], card 0 = the owner
    std::vector<std::array<std::vector<int>, kMaxMats>> bound;                        // [group][matrix]: the first row of each card, n_out
    bool checked = false;
    int via[kKinds][9] = {};
    size_t card_bytes = 0;
    ~Shared() {
        for (Card& c : cards) { const OnDev on(c.dev); if (c.base) cudaFree(c.base); }
        (void) cudaGetLastError();
    }
};

bool DenseSplit::asked() {
    static const std::string s = env_of(std::getenv("STRATA_DENSE_SPLIT"));
    return s == "in" || s == "all" || s == "1";
}
bool DenseSplit::asked_out() {
    static const std::string s = env_of(std::getenv("STRATA_DENSE_SPLIT"));
    return s == "all" || s == "1";
}
bool DenseSplit::batch_on() {
    static const std::string s = env_of(std::getenv("STRATA_DENSE_SPLIT_BATCH"));
    return s.empty() || std::atoi(s.c_str()) != 0;
}

DenseSplit::~DenseSplit() {
    for (Peer& p : peers_) {
        const OnDev on(p.dev);
        if (p.stream) { (void) cudaStreamSynchronize(p.stream); (void) cudaStreamDestroy(p.stream); }
        if (p.done) (void) cudaEventDestroy(p.done);
        if (p.xq) cudaFree(p.xq);
        if (p.xil) cudaFree(p.xil);
        if (p.out) cudaFree(p.out);
    }
    if (home_ >= 0) {
        const OnDev on(home_);
        for (Peer& p : peers_) if (p.land) cudaFree(p.land);
        if (in_) (void) cudaEventDestroy(in_);
        if (packed_) cudaFree(packed_);
    }
    (void) cudaGetLastError();
}

std::unique_ptr<DenseSplit> DenseSplit::make(std::vector<Group> groups, int max_t, const std::string& name) {
    const std::vector<int>& devs = head_split_devices();
    if (!asked() || devs.size() < 2 || groups.empty()) return nullptr;
    std::unique_ptr<DenseSplit> d(new DenseSplit());
    d->groups_ = std::move(groups);
    d->max_t_ = std::min(max_t, 8);   // native_mmvq's columns
    std::string why;
    bool ok = false;
    try {
        if (cudaGetDevice(&d->home_) != cudaSuccess) throw std::runtime_error("no current card");
        std::vector<int> others;
        for (int x : devs) if (x != d->home_ && std::find(others.begin(), others.end(), x) == others.end()) others.push_back(x);
        ok = d->open(others, why) && d->check(name, why);
    } catch (const std::exception& e) {
        why = e.what();
    }
    if (ok) return d;
    (void) cudaGetLastError();
    std::fprintf(stderr, "strata: STRATA_DENSE_SPLIT: %s stay on one card: %s\n", name.c_str(), why.c_str());
    return nullptr;
}

bool DenseSplit::open(const std::vector<int>& others, std::string& why) {
    using namespace strata::kernels;
    if (others.empty()) { why = "the layer split has no other card"; return false; }
    if ((int) others.size() + 1 > kMaxCards) { why = "more than " + std::to_string(kMaxCards) + " cards"; return false; }
    if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && std::atoi(np) != 0) { why = "STRATA_PEER_NO_P2P is set"; return false; }
    for (int d : others)
        if (!peer_access(home_, d) || !peer_access(d, home_)) {
            why = "cards " + std::to_string(home_) + " and " + std::to_string(d) + " cannot copy to each other directly";
            return false;
        }
    const int cards = (int) others.size() + 1;
    for (size_t g = 0; g < groups_.size(); ++g) {
        const Group& gr = groups_[g];
        if (gr.mats.empty() || (int) gr.mats.size() > kMaxMats || gr.kind < 0 || gr.kind >= kKinds) { why = "an unknown layer shape"; return false; }
        int64_t rows = 0;
        for (const Mat& m : gr.mats) {
            if (m.w == nullptr || !native_mmvq_supported(m.type)) { why = "a matrix of an unsupported type"; return false; }
            if (m.n_out < 64 * cards) { why = "too few rows"; return false; }
            rows += m.n_out;
        }
        max_rows_ = std::max(max_rows_, rows);
        max_in_ = std::max(max_in_, gr.n_in);
        by_w_[gr.mats[0].w] = (int) g;
    }

    {   // the slices: one block per other card, made by whoever asks first
        static std::map<const void*, std::weak_ptr<Shared>> registry;
        const std::lock_guard<std::mutex> lock(registry_mutex());
        const void* key = groups_[0].mats[0].w;
        shared_ = registry[key].lock();
        if (shared_ != nullptr && shared_->slice.size() != groups_.size()) { why = "another user divides these layers differently"; return false; }
        if (shared_ == nullptr) {
            auto s = std::make_shared<Shared>();
            s->slice.resize(groups_.size());
            s->bound.resize(groups_.size());
            std::vector<size_t> need((size_t) cards, 0);
            for (int pass = 0; pass < 2; ++pass) {   // 0: how much each card needs; 1: the copies
                if (pass == 1)
                    for (int c = 1; c < cards; ++c) {
                        const OnDev on(others[(size_t) c - 1]);
                        size_t free_b = 0, total_b = 0;
                        ck(cudaMemGetInfo(&free_b, &total_b), "memory");
                        void* p = nullptr;
                        if (free_b < need[(size_t) c] + ((size_t) 768 << 20) || cudaMalloc(&p, need[(size_t) c]) != cudaSuccess) {
                            why = "not enough memory on card " + std::to_string(others[(size_t) c - 1]) + " (" + std::to_string(free_b >> 20) +
                                  " MiB free, " + std::to_string(need[(size_t) c] >> 20) + " MiB and 768 MiB of room needed)";
                            return false;
                        }
                        s->cards.push_back({others[(size_t) c - 1], p});
                        s->card_bytes = std::max(s->card_bytes, need[(size_t) c]);
                    }
                std::fill(need.begin(), need.end(), (size_t) 0);
                for (size_t g = 0; g < groups_.size(); ++g)
                    for (size_t m = 0; m < groups_[g].mats.size(); ++m) {
                        const Mat& mt = groups_[g].mats[m];
                        const size_t row_b = native_mmvq_weight_bytes(mt.type, groups_[g].n_in, 1);
                        const std::vector<int> b = head_split_bounds(mt.n_out, cards);
                        s->bound[g][m] = b;
                        s->slice[g][m][0] = mt.w;
                        for (int c = 1; c < cards; ++c) {
                            const size_t bytes = (size_t) (b[(size_t) c + 1] - b[(size_t) c]) * row_b;
                            if (pass == 1) {
                                void* to = (uint8_t*) s->cards[(size_t) c - 1].base + need[(size_t) c];
                                s->slice[g][m][(size_t) c] = to;
                                ck(cudaMemcpyPeer(to, others[(size_t) c - 1], (const uint8_t*) mt.w + (size_t) b[(size_t) c] * row_b, home_, bytes),
                                   "copying a slice");
                            }
                            need[(size_t) c] += (bytes + 255) / 256 * 256;
                        }
                    }
            }
            registry[key] = s;
            shared_ = s;
        }
    }

    const size_t block = (size_t) max_t_ * (size_t) max_rows_ * sizeof(float);
    ck(cudaEventCreateWithFlags(&in_, cudaEventDisableTiming), "event");
    ck(cudaMalloc((void**) &packed_, block), "buffers");
    peers_.resize(others.size());
    for (size_t i = 0; i < others.size(); ++i) {
        Peer& p = peers_[i];
        p.dev = others[i];
        ck(cudaMalloc((void**) &p.land, block), "buffers");
        const OnDev on(p.dev);
        ck(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming), "event");
        ck(cudaMalloc(&p.xq, native_q8_1_bytes(max_in_, max_t_)), "buffers");
        ck(cudaMalloc(&p.xil, native_q8_1_il_bytes(max_in_, std::max(4, max_t_))), "buffers");
        ck(cudaMalloc((void**) &p.out, block), "buffers");
    }
    return true;
}

bool DenseSplit::takes(const void* w, int T) const {
    const auto it = by_w_.find(w);
    if (it == by_w_.end() || T < 1 || T > max_t_) return false;
    return shared_->via[groups_[(size_t) it->second].kind][T] != kWhole;
}

void DenseSplit::record(const void* w, const void* xq, void* xil, bool& il_ready, float* const* out, int T, cudaStream_t cs) {
    const int g = by_w_.at(w);
    run(g, (Via) shared_->via[groups_[(size_t) g].kind][T], xq, xil, il_ready, out, T, cs);
}

void DenseSplit::run(int g, Via via, const void* xq, void* xil, bool& il_ready, float* const* out, int T, cudaStream_t cs) {
    const Group& gr = groups_[(size_t) g];
    const int nm = (int) gr.mats.size();
    if (via == kWhole) {
        for (int m = 0; m < nm; ++m) rows_of(gr.mats[(size_t) m].type, gr.mats[(size_t) m].w, xq, xil, il_ready, out[m], gr.n_in,
                                             gr.mats[(size_t) m].n_out, T, cs);
        return;
    }
    const auto& bound = shared_->bound[(size_t) g];
    const auto& slice = shared_->slice[(size_t) g];
    Place pl;
    pl.T = T;
    auto place = [&](const float* src, int m, int begin, int rows) {
        const int k = pl.n++;
        pl.src[k] = src; pl.dst[k] = out[m] + begin; pl.rows[k] = rows; pl.stride[k] = gr.mats[(size_t) m].n_out;
        pl.end[k] = (k > 0 ? pl.end[k - 1] : 0) + rows * T;
    };
    ck(cudaEventRecord(in_, cs), "start");
    const size_t xq_bytes = strata::kernels::native_q8_1_bytes(gr.n_in, T);
    for (size_t i = 0; i < peers_.size(); ++i) {
        Peer& p = peers_[i];
        const OnDev on(p.dev);
        ck(cudaStreamWaitEvent(p.stream, in_, 0), "start");
        ck(cudaMemcpyAsync(p.xq, xq, xq_bytes, cudaMemcpyDeviceToDevice, p.stream), "sending the input");
        float* const to = via == kDirect ? p.land : p.out;
        bool p_il = false;
        size_t at = 0;
        for (int m = 0; m < nm; ++m) {
            const int begin = bound[(size_t) m][i + 1], rows = bound[(size_t) m][i + 2] - begin;
            rows_of(gr.mats[(size_t) m].type, slice[(size_t) m][i + 1], p.xq, xil != nullptr ? p.xil : nullptr, p_il, to + at, gr.n_in, rows, T, p.stream);
            place(p.land + at, m, begin, rows);
            at += (size_t) rows * (size_t) T;
        }
        if (via == kCopy) ck(cudaMemcpyAsync(p.land, p.out, at * sizeof(float), cudaMemcpyDeviceToDevice, p.stream), "returning the rows");
        ck(cudaEventRecord(p.done, p.stream), "end");
    }
    // the owner's rows: one column goes straight into place, several are computed packed and placed with the others'
    size_t at = 0;
    for (int m = 0; m < nm; ++m) {
        const int rows = bound[(size_t) m][1];
        float* const y = T == 1 ? out[m] : packed_ + at;
        rows_of(gr.mats[(size_t) m].type, gr.mats[(size_t) m].w, xq, xil, il_ready, y, gr.n_in, rows, T, cs);
        if (T > 1) place(y, m, 0, rows);
        at += (size_t) rows * (size_t) T;
    }
    for (Peer& p : peers_) ck(cudaStreamWaitEvent(cs, p.done, 0), "end");
    place_rows<<<(unsigned) ((pl.end[pl.n - 1] + 255) / 256), 256, 0, cs>>>(pl);
    ck(cudaGetLastError(), "placing the rows");
}

// Every group against its undivided matrices, bit by bit, for every column count and both ways back; then one group of each kind is timed
// in a captured graph that runs it 8 times in a row, as the engine's windows run one layer after another.
bool DenseSplit::check(const std::string& name, std::string& why) {
    using namespace strata::kernels;
    Shared& sh = *shared_;
    static std::mutex check_mutex;
    const std::lock_guard<std::mutex> lock(check_mutex);
    if (sh.checked) return true;
    const std::string want = env_of(std::getenv("STRATA_DENSE_SPLIT_VIA"));
    const int T = max_t_, timed = std::min(max_t_, 4);
    constexpr int kChain = 8;
    struct Bufs {
        std::vector<void*> p;
        cudaStream_t cs = nullptr;
        cudaGraphExec_t exec = nullptr;
        ~Bufs() {
            if (cs) (void) cudaStreamSynchronize(cs);
            if (exec) (void) cudaGraphExecDestroy(exec);
            for (void* q : p) cudaFree(q);
            if (cs) (void) cudaStreamDestroy(cs);
        }
        void* get(size_t n) { void* q = nullptr; ck(cudaMalloc(&q, n), "check buffers"); p.push_back(q); return q; }
    } m;
    ck(cudaStreamCreateWithFlags(&m.cs, cudaStreamNonBlocking), "check stream");
    const size_t cells = (size_t) T * (size_t) max_rows_;
    float* const x = (float*) m.get((size_t) T * (size_t) max_in_ * sizeof(float));
    void* const xq = m.get(native_q8_1_bytes(max_in_, T));
    void* const xil = m.get(native_q8_1_il_bytes(max_in_, std::max(4, T)));
    float* const y = (float*) m.get(cells * sizeof(float));
    std::vector<float> hx((size_t) T * (size_t) max_in_), one(cells), two(cells);
    uint32_t r = 2463534242u;   // xorshift: a fixed input, the same at every start
    for (float& v : hx) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; v = (float) ((int32_t) r) / 2147483648.0f; }
    ck(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "check input");

    auto outs = [&](const Group& g, int n, float* (&out)[kMaxMats]) {
        size_t at = 0;
        for (size_t k = 0; k < g.mats.size(); ++k) { out[k] = y + at; at += (size_t) n * (size_t) g.mats[k].n_out; }
        return at;
    };
    auto once = [&](int g, Via via, int n, std::vector<float>& to) {
        float* out[kMaxMats] = {};
        const size_t used = outs(groups_[(size_t) g], n, out);
        ck(cudaMemsetAsync(y, 0xff, used * sizeof(float), m.cs), "check");
        native_quantize_q8_1(x, xq, groups_[(size_t) g].n_in, n, m.cs);
        bool il = false;
        run(g, via, xq, xil, il, out, n, m.cs);
        ck(cudaStreamSynchronize(m.cs), "check run");
        ck(cudaMemcpy(to.data(), y, used * sizeof(float), cudaMemcpyDeviceToHost), "check output");
        return used;
    };
    for (size_t g = 0; g < groups_.size(); ++g)
        for (int n = 1; n <= T; ++n) {
            const size_t used = once((int) g, kWhole, n, one);
            for (const Via via : {kCopy, kDirect}) {
                (void) once((int) g, via, n, two);
                if (std::memcmp(one.data(), two.data(), used * sizeof(float)) != 0) {
                    why = "group " + std::to_string(g) + " differs from the whole matrices (" + std::to_string(n) + " columns, " +
                          (via == kCopy ? "copied" : "written directly") + ")";
                    return false;
                }
            }
        }

    static const char* const kinds[kKinds] = {"GDN in", "QSA in", "GDN out", "QSA out"};
    std::string times;
    bool any = false;
    for (int kind = 0; kind < kKinds; ++kind) {
        int g = -1;
        for (size_t i = 0; i < groups_.size() && g < 0; ++i) if (groups_[i].kind == kind) g = (int) i;
        if (g < 0) continue;
        times += std::string("; ") + kinds[kind];
        for (int n = 1; n <= timed; ++n) {
            float* out[kMaxMats] = {};
            (void) outs(groups_[(size_t) g], n, out);
            native_quantize_q8_1(x, xq, groups_[(size_t) g].n_in, n, m.cs);
            ck(cudaStreamSynchronize(m.cs), "check");
            double us[3] = {1e9, 1e9, 1e9};
            for (const Via via : {kWhole, kCopy, kDirect}) {
                ck(cudaStreamBeginCapture(m.cs, cudaStreamCaptureModeThreadLocal), "check capture");
                std::string failed;
                try {
                    for (int k = 0; k < kChain; ++k) { bool il = false; run(g, via, xq, xil, il, out, n, m.cs); }
                } catch (const std::exception& e) { failed = e.what(); }
                cudaGraph_t gr = nullptr;
                const cudaError_t ce = cudaStreamEndCapture(m.cs, &gr);
                const cudaError_t ie = failed.empty() && ce == cudaSuccess ? cudaGraphInstantiate(&m.exec, gr, 0) : ce;
                if (gr) (void) cudaGraphDestroy(gr);
                if (!failed.empty()) { why = failed; return false; }
                ck(ie, "check capture");
                for (int k = 0; k < 8; ++k) {
                    const auto t0 = std::chrono::steady_clock::now();
                    ck(cudaGraphLaunch(m.exec, m.cs), "check launch");
                    ck(cudaStreamSynchronize(m.cs), "check launch");
                    const double d = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kChain;
                    if (k > 1) us[via] = std::min(us[via], d);
                }
                ck(cudaGraphExecDestroy(m.exec), "check");
                m.exec = nullptr;
            }
            Via best = us[kDirect] < us[kCopy] ? kDirect : kCopy;
            if (want == "copy") best = kCopy;
            if (want == "direct") best = kDirect;
            if (us[best] > 0.97 * us[kWhole]) best = kWhole;
            sh.via[kind][n] = best;
            any = any || best != kWhole;
            char b[96];
            std::snprintf(b, sizeof b, "%s %d: %.0f -> %.0f copied, %.0f direct%s", n > 1 ? "," : "", n, us[kWhole], us[kCopy], us[kDirect],
                          best == kWhole ? " (kept whole)" : "");
            times += b;
        }
        for (int n = timed + 1; n <= 8; ++n) sh.via[kind][n] = sh.via[kind][timed];
    }
    if (!any) { why = "dividing them gains nothing" + times; return false; }
    sh.checked = true;
    std::fprintf(stderr, "strata: STRATA_DENSE_SPLIT: %s: %zu groups of matrices on %zu cards, output identical, up to %zu MiB on each other card; "
                         "us by columns%s\n", name.c_str(), groups_.size(), peers_.size() + 1, sh.card_bytes >> 20, times.c_str());
    return true;
}

}  // namespace strata::core
#endif
