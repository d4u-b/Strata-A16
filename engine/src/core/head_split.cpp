#include "strata/core/head_split.hpp"

#if defined(STRATA_HAVE_HEAD_SPLIT)
#include "strata/kernels/native_mmvq.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <stdexcept>

namespace strata::core {
namespace {

struct OnDev {
    int prev = -1;
    explicit OnDev(int dev) { if (cudaGetDevice(&prev) != cudaSuccess) prev = -1; (void) cudaSetDevice(dev); }
    ~OnDev() { if (prev >= 0) (void) cudaSetDevice(prev); }
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("head split: ") + what + ": " + cudaGetErrorString(e));
}

bool wanted(const char* what) {
    const char* v = std::getenv("STRATA_HEAD_SPLIT");
    if (v == nullptr || v[0] == '\0') return false;
    const std::string s(v);
    return s == "all" || s == "1" || s == what;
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

std::vector<int>& devices() { static std::vector<int> d; return d; }
std::mutex& registry_mutex() { static std::mutex m; return m; }

}  // namespace

std::vector<int> head_split_bounds(int rows, int parts) {
    std::vector<int> b{0};
    for (int i = 1; i < parts; ++i) b.push_back((int) ((int64_t) rows * i / parts / 64 * 64));
    b.push_back(rows);
    return b;
}

void head_split_set_devices(const std::vector<int>& d) { devices() = d; }
const std::vector<int>& head_split_devices() { return devices(); }

/// The weight slices on the other cards, shared by every user of one head.
struct HeadSplit::Slices {
    std::vector<std::pair<int, void*>> w;   // (device, rows)
    ~Slices() {
        for (auto& [dev, p] : w) { const OnDev on(dev); if (p) cudaFree(p); }
        (void) cudaGetLastError();
    }
};

HeadSplit::~HeadSplit() {
    for (Peer& p : peers_) {
        const OnDev on(p.dev);
        if (p.stream) { (void) cudaStreamSynchronize(p.stream); (void) cudaStreamDestroy(p.stream); }
        if (p.done) (void) cudaEventDestroy(p.done);
        if (p.xq) cudaFree(p.xq);
        if (p.xil) cudaFree(p.xil);
        if (p.logits) cudaFree(p.logits);
    }
    if (home_ >= 0) {
        const OnDev on(home_);
        if (in_) (void) cudaEventDestroy(in_);
        if (packed_) cudaFree(packed_);
    }
    (void) cudaGetLastError();
}

std::unique_ptr<HeadSplit> HeadSplit::make(const char* what, int type, const void* weights, int n_in, int n_out, int max_t) {
    if (!wanted(what) || devices().size() < 2 || weights == nullptr || max_t < 1) return nullptr;
    std::unique_ptr<HeadSplit> h(new HeadSplit());
    h->type_ = type; h->n_in_ = n_in; h->n_out_ = n_out; h->max_t_ = max_t; h->weights_ = weights;
    std::string why;
    bool ok = false;
    try {
        ok = h->open(weights, why) && h->check(what, why);
    } catch (const std::exception& e) {
        why = e.what();
    }
    if (ok) return h;
    (void) cudaGetLastError();
    std::fprintf(stderr, "strata: STRATA_HEAD_SPLIT: the %s head stays on one card: %s\n", what, why.c_str());
    return nullptr;
}

bool HeadSplit::open(const void* weights, std::string& why) {
    using namespace strata::kernels;
    if (cudaGetDevice(&home_) != cudaSuccess) { why = "no current card"; return false; }
    if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && std::atoi(np) != 0) { why = "STRATA_PEER_NO_P2P is set"; return false; }
    std::vector<int> others;
    for (int d : devices()) if (d != home_ && std::find(others.begin(), others.end(), d) == others.end()) others.push_back(d);
    if (others.empty()) { why = "the layer split has no other card"; return false; }
    for (int d : others)
        if (!peer_access(home_, d) || !peer_access(d, home_)) {
            why = "cards " + std::to_string(home_) + " and " + std::to_string(d) + " cannot copy to each other directly";
            return false;
        }
    const std::vector<int> b = head_split_bounds(n_out_, (int) others.size() + 1);
    for (size_t i = 0; i + 1 < b.size(); ++i) if (b[i + 1] <= b[i]) { why = "too few rows"; return false; }
    home_rows_ = b[1];
    const size_t row_b = (size_t) native_mmvq_weight_bytes(type_, n_in_, 1);

    {   // the slices: one copy per head, whoever asks first makes it
        static std::map<const void*, std::weak_ptr<Slices>> registry;
        const std::lock_guard<std::mutex> lock(registry_mutex());
        slices_ = registry[weights].lock();
        if (slices_ == nullptr) {
            auto s = std::make_shared<Slices>();
            for (size_t i = 0; i < others.size(); ++i) {
                const size_t bytes = (size_t) (b[i + 2] - b[i + 1]) * row_b;
                const OnDev on(others[i]);
                void* p = nullptr;
                if (cudaMalloc(&p, bytes) != cudaSuccess) { why = "not enough memory on card " + std::to_string(others[i]); return false; }
                s->w.emplace_back(others[i], p);
                ck(cudaMemcpyPeer(p, others[i], (const uint8_t*) weights + (size_t) b[i + 1] * row_b, home_, bytes), "copying a slice");
            }
            registry[weights] = s;
            slices_ = s;
        }
    }

    ck(cudaEventCreateWithFlags(&in_, cudaEventDisableTiming), "event");
    ck(cudaMalloc((void**) &packed_, (size_t) max_t_ * (size_t) home_rows_ * sizeof(float)), "buffers");
    peers_.resize(others.size());
    for (size_t i = 0; i < others.size(); ++i) {
        Peer& p = peers_[i];
        p.dev = others[i];
        p.begin = b[i + 1];
        p.rows = b[i + 2] - b[i + 1];
        p.weights = slices_->w[i].second;
        const OnDev on(p.dev);
        ck(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming), "event");
        ck(cudaMalloc(&p.xq, (size_t) native_q8_1_bytes(n_in_, max_t_)), "buffers");
        ck(cudaMalloc(&p.xil, (size_t) native_q8_1_il_bytes(n_in_, std::max(4, max_t_))), "buffers");
        ck(cudaMalloc((void**) &p.logits, (size_t) max_t_ * (size_t) p.rows * sizeof(float)), "buffers");
    }
    return true;
}

namespace {
void rows_of(int type, const void* w, const void* xq, void* xil, float* y, int n_in, int n_out, int T, cudaStream_t s) {
    using namespace strata::kernels;
    if (xil != nullptr && T >= 2 && native_mmvq_il_supported(type, T, n_out)) {
        native_q8_1_interleave(xq, xil, n_in, T, s);
        native_mmvq_il(type, w, xq, xil, y, n_in, n_out, T, s);
    } else {
        native_mmvq(type, w, xq, y, n_in, n_out, T, s);
    }
}
}  // namespace

void HeadSplit::whole(const void* xq, void* xil, float* logits, int T, cudaStream_t cs) const {
    rows_of(type_, weights_, xq, xil, logits, n_in_, n_out_, T, cs);
}

void HeadSplit::record(const void* xq, void* xil, float* logits, int T, cudaStream_t cs) {
    if (T < 1 || T > max_t_) throw std::runtime_error("head split: window too large");
    const size_t xq_bytes = (size_t) strata::kernels::native_q8_1_bytes(n_in_, T);
    ck(cudaEventRecord(in_, cs), "start");
    for (Peer& p : peers_) {
        const OnDev on(p.dev);
        ck(cudaStreamWaitEvent(p.stream, in_, 0), "start");
        ck(cudaMemcpyAsync(p.xq, xq, xq_bytes, cudaMemcpyDeviceToDevice, p.stream), "sending the input");
        rows_of(type_, p.weights, p.xq, p.xil, p.logits, n_in_, p.rows, T, p.stream);
    }
    // the owner's slice: one column goes straight into place; several share one read of the weights, so they are computed
    // packed and then moved to their columns
    rows_of(type_, weights_, xq, xil, T == 1 ? logits : packed_, n_in_, home_rows_, T, cs);
    for (int t = 0; T > 1 && t < T; ++t)
        ck(cudaMemcpyAsync(logits + (size_t) t * (size_t) n_out_, packed_ + (size_t) t * (size_t) home_rows_,
                           (size_t) home_rows_ * sizeof(float), cudaMemcpyDeviceToDevice, cs), "placing the logits");
    for (Peer& p : peers_) {
        {
            const OnDev on(p.dev);
            for (int t = 0; t < T; ++t)
                ck(cudaMemcpyAsync(logits + (size_t) t * (size_t) n_out_ + p.begin, p.logits + (size_t) t * (size_t) p.rows,
                                   (size_t) p.rows * sizeof(float), cudaMemcpyDeviceToDevice, p.stream), "returning the logits");
            ck(cudaEventRecord(p.done, p.stream), "end");
        }
        ck(cudaStreamWaitEvent(cs, p.done, 0), "end");
    }
}

// The split head against the whole one, for 1 to 4 columns, through a captured graph as the engine runs it: every bit of every
// logit must agree. The log line gives both times (the fastest of 5 launches each).
bool HeadSplit::check(const char* what, std::string& why) {
    using namespace strata::kernels;
    const int T = std::min(max_t_, 4);
    const size_t cells = (size_t) T * (size_t) n_out_;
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
    float* const x = (float*) m.get((size_t) T * (size_t) n_in_ * sizeof(float));
    void* const xq = m.get((size_t) native_q8_1_bytes(n_in_, T));
    void* const xil = m.get((size_t) native_q8_1_il_bytes(n_in_, std::max(4, T)));
    float* const y = (float*) m.get(cells * sizeof(float));
    std::vector<float> hx((size_t) T * (size_t) n_in_), one(cells), two(cells);
    uint32_t r = 2463534242u;   // xorshift: a fixed input, the same at every start
    for (float& v : hx) { r ^= r << 13; r ^= r >> 17; r ^= r << 5; v = (float) ((int32_t) r) / 2147483648.0f; }
    ck(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "check input");
    std::string times;
    for (int n = 1; n <= T; ++n) {
        native_quantize_q8_1(x, xq, n_in_, n, m.cs);
        ck(cudaStreamSynchronize(m.cs), "check");
        double ms[2] = {1e9, 1e9};
        for (int side = 0; side < 2; ++side) {
            ck(cudaMemset(y, 0xff, cells * sizeof(float)), "check");
            ck(cudaStreamBeginCapture(m.cs, cudaStreamCaptureModeThreadLocal), "check capture");
            std::string failed;
            try {
                if (side == 0) whole(xq, xil, y, n, m.cs); else record(xq, xil, y, n, m.cs);
            } catch (const std::exception& e) { failed = e.what(); }
            cudaGraph_t g = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(m.cs, &g);
            const cudaError_t ie = failed.empty() && ce == cudaSuccess ? cudaGraphInstantiate(&m.exec, g, 0) : ce;
            if (g) (void) cudaGraphDestroy(g);
            if (!failed.empty()) { why = failed; return false; }
            ck(ie, "check capture");
            for (int k = 0; k < 6; ++k) {
                const auto t0 = std::chrono::steady_clock::now();
                ck(cudaGraphLaunch(m.exec, m.cs), "check launch");
                ck(cudaStreamSynchronize(m.cs), "check launch");
                const double d = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (k > 0) ms[side] = std::min(ms[side], d);
            }
            ck(cudaGraphExecDestroy(m.exec), "check");
            m.exec = nullptr;
            std::vector<float>& out = side == 0 ? one : two;
            ck(cudaMemcpy(out.data(), y, (size_t) n * (size_t) n_out_ * sizeof(float), cudaMemcpyDeviceToHost), "check output");
        }
        if (std::memcmp(one.data(), two.data(), (size_t) n * (size_t) n_out_ * sizeof(float)) != 0) {
            why = "its logits differ from the whole head's (" + std::to_string(n) + " columns)";
            return false;
        }
        char b[64];
        std::snprintf(b, sizeof b, "%s%d: %.2f -> %.2f", n > 1 ? ", " : "", n, ms[0], ms[1]);
        times += b;
    }
    std::fprintf(stderr, "strata: STRATA_HEAD_SPLIT: the %s head (%d rows) on %zu cards, logits identical; ms by columns %s\n", what,
                 n_out_, peers_.size() + 1, times.c_str());
    return true;
}

}  // namespace strata::core
#endif
