#include "strata/core/expert_split.hpp"

#if defined(STRATA_HAVE_EXPERT_SPLIT)
#include "strata/kernels/verify_kernels.hpp"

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

constexpr int kM = ExpertSplit::kMaxEntries;
constexpr size_t kRoom = (size_t) 1024 << 20;   // what a card keeps free after its copies (the window graphs come later)
// One card's plan: counts[4] | start[kM + 1] | dst[kM] | tok[kM] | pad | ptr[kM] (8 bytes each).
constexpr int kStart = 4, kDst = kStart + kM + 1, kTok = kDst + kM, kPtr = (kTok + kM + 1) & ~1, kPlanInts = kPtr + 2 * kM;

/// What one card computes of a window's routed experts. Every card runs this on the same ids (the other cards read the
/// owner's, a few bytes over the direct link) and reaches the same division:
/// an expert belongs to the card of its class (expert % cards, 0 = the owner); a class that would pass `rows` entries leaves
/// the rest of its experts to the owner. Groups are distinct experts in routing order, their entries ascending.
struct XsPlan {
    const int32_t* ids = nullptr;
    int n = 0, k = 0, n_expert = 0, cards = 0, me = 0, rows = 0;
    const int32_t* res = nullptr;                    // the owner: the layer's slots
    const uint8_t* cache_base = nullptr;
    const unsigned long long* slot_off = nullptr;
    long long blob = 0;
    const unsigned long long* tab = nullptr;         // another card: its address of each expert of its class (0: none)
    int32_t* plan = nullptr;
    int32_t* where = nullptr;                        // the owner: [other card][row] -> entry, -1 = none
};

__global__ void __launch_bounds__(kM) xs_plan(const XsPlan p) {
    __shared__ int s_id[kM], s_first[kM], s_rank[kM], s_cnt[kM], s_cls[kM], s_grp[kM], s_at[kM];
    __shared__ int s_bad, s_groups, s_entries;
    const int i = threadIdx.x;
    if (i == 0) s_bad = 0;
    if (i < p.n) s_id[i] = p.ids[i];
    __syncthreads();
    if (i < p.n) {
        const int e = s_id[i];
        int first = i, rank = 0, cnt = 0;
        for (int j = 0; j < p.n; ++j)
            if (s_id[j] == e) {
                if (j < first) first = j;
                if (j < i) ++rank;
                ++cnt;
            }
        s_first[i] = first; s_rank[i] = rank; s_cnt[i] = cnt;
        bool bad = e < 0 || e >= p.n_expert;
        if (!bad && p.me == 0) bad = p.res[e] < 0;
        if (!bad && p.me != 0 && e % p.cards == p.me) bad = p.tab[e] == 0ull;
        if (bad) atomicOr(&s_bad, 1);
    }
    __syncthreads();
    if (i == 0) {
        int used[ExpertSplit::kMaxCards], groups[ExpertSplit::kMaxCards];
        for (int c = 0; c < ExpertSplit::kMaxCards; ++c) { used[c] = 0; groups[c] = 0; }
        if (!s_bad)
            for (int j = 0; j < p.n; ++j) {
                if (s_first[j] != j) continue;
                int c = s_id[j] % p.cards;
                if (c != 0 && used[c] + s_cnt[j] > p.rows) c = 0;
                s_cls[j] = c; s_grp[j] = groups[c]++; s_at[j] = used[c];
                used[c] += s_cnt[j];
            }
        s_groups = groups[p.me]; s_entries = used[p.me];
        p.plan[0] = s_groups; p.plan[1] = s_entries; p.plan[2] = 0; p.plan[3] = 0;
        p.plan[kStart + s_groups] = s_entries;
        if (p.me == 0)
            for (int c = 1; c < p.cards; ++c)
                for (int r = used[c]; r < p.rows; ++r) p.where[(c - 1) * p.rows + r] = -1;
    }
    __syncthreads();
    if (i >= p.n || s_bad) return;
    const int j = s_first[i], c = s_cls[j], pos = s_at[j] + s_rank[i];
    if (c == p.me) {
        p.plan[kDst + pos] = p.me == 0 ? i : pos;   // the owner writes the entry's own row, another card packs its rows
        p.plan[kTok + pos] = i / p.k;
        if (i == j) {
            const int e = s_id[i];
            unsigned long long a;
            if (p.me == 0) {
                const int slot = p.res[e];
                a = (unsigned long long) (p.cache_base + (p.slot_off ? (size_t) p.slot_off[slot] : (size_t) slot * (size_t) p.blob));
            } else {
                a = p.tab[e];
            }
            ((unsigned long long*) (p.plan + kPtr))[s_grp[j]] = a;
            p.plan[kStart + s_grp[j]] = s_at[j];
        }
    }
    if (p.me == 0 && c != 0) p.where[(c - 1) * p.rows + pos] = i;
}

/// The other cards' rows into the entries' own rows: out[where[c][r]] = land[c][r].
struct XsPlace {
    const int32_t* where = nullptr;
    int rows = 0, others = 0, n_embd = 0;
    const float* land[ExpertSplit::kMaxCards - 1] = {};
    float* out = nullptr;
};

__global__ void xs_place(const XsPlace p) {
    const long long i = (long long) blockIdx.x * blockDim.x + threadIdx.x;
    const long long per = (long long) p.rows * p.n_embd;
    const int c = (int) (i / per);
    if (c >= p.others) return;
    const int j = (int) (i - (long long) c * per);
    const int r = j / p.n_embd, col = j - r * p.n_embd;
    const int e = p.where[c * p.rows + r];
    if (e >= 0) p.out[(size_t) e * (size_t) p.n_embd + (size_t) col] = p.land[c][j];
}

struct OnDev {
    int prev = -1;
    explicit OnDev(int dev) { if (cudaGetDevice(&prev) != cudaSuccess) prev = -1; (void) cudaSetDevice(dev); }
    ~OnDev() { if (prev >= 0) (void) cudaSetDevice(prev); }
};

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("expert split: ") + what + ": " + cudaGetErrorString(e));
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
size_t up256(size_t n) { return (n + 255) / 256 * 256; }

void grouped(const strata::kernels::NativeExpertLayout& L, const int32_t* plan, int cap, const void* xq, void* scratch, float* out,
             cudaStream_t s) {
    strata::kernels::native_expert_grouped(L, (const unsigned long long*) (plan + kPtr), plan + kStart, plan, plan + kDst, plan + kTok, cap, cap,
                                           xq, scratch, out, s, 0);
}

}  // namespace

/// What every user of the same slots shares: the copies on the other cards, their tables and the check's verdict.
struct ExpertSplit::Shared {
    struct Card { int dev = -1; void* base = nullptr; unsigned long long* tab = nullptr; };   // tab: [layer][expert] on the card
    std::vector<Card> cards;
    int checked_t = 0;   // the widest window the check has covered (0: not run)
    bool divide[kM + 1] = {};
    size_t card_bytes = 0;
    ~Shared() {
        for (Card& c : cards) {
            const OnDev on(c.dev);
            if (c.base) cudaFree(c.base);
            if (c.tab) cudaFree(c.tab);
        }
        (void) cudaGetLastError();
    }
};

bool ExpertSplit::asked() {
    static const std::string s = env_of(std::getenv("STRATA_MOE_SPLIT"));
    return !s.empty() && std::atoi(s.c_str()) != 0;
}
bool ExpertSplit::batch_on() {
    static const std::string s = env_of(std::getenv("STRATA_MOE_SPLIT_BATCH"));
    return !s.empty() && std::atoi(s.c_str()) != 0;
}

ExpertSplit::~ExpertSplit() {
    for (Peer& p : peers_) {
        const OnDev on(p.dev);
        if (p.stream) { (void) cudaStreamSynchronize(p.stream); (void) cudaStreamDestroy(p.stream); }
        if (p.done) (void) cudaEventDestroy(p.done);
        if (p.xq) cudaFree(p.xq);
        if (p.plan) cudaFree(p.plan);
        if (p.scratch) cudaFree(p.scratch);
        if (p.out) cudaFree(p.out);
    }
    if (home_ >= 0) {
        const OnDev on(home_);
        for (Peer& p : peers_) if (p.land) cudaFree(p.land);
        if (in_) (void) cudaEventDestroy(in_);
        if (plan_) cudaFree(plan_);
        if (where_) cudaFree(where_);
        if (scratch_) cudaFree(scratch_);
    }
    (void) cudaGetLastError();
}

std::unique_ptr<ExpertSplit> ExpertSplit::make(std::vector<Layer> layers, const Table& table, int n_expert, int k, int max_t,
                                               const std::string& name) {
    const std::vector<int>& devs = head_split_devices();
    if (!asked() || devs.size() < 2 || layers.empty()) return nullptr;
    std::unique_ptr<ExpertSplit> d(new ExpertSplit());
    d->layers_ = std::move(layers);
    d->table_ = table;
    d->n_expert_ = n_expert;
    d->k_ = k;
    d->max_t_ = k > 0 ? std::min(max_t, kM / k) : 0;
    if (const char* v = std::getenv("STRATA_MOE_SPLIT_SPARE"); v != nullptr && v[0] != '\0') d->spare_ = std::max(0, std::atoi(v));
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
    std::fprintf(stderr, "strata: STRATA_MOE_SPLIT: %s keep their experts on one card: %s\n", name.c_str(), why.c_str());
    return nullptr;
}

int ExpertSplit::rows_for(int n) const {
    const int cards = (int) peers_.size() + 1, all = n * k_;
    return std::min(all, (all + cards - 1) / cards + spare_);
}

bool ExpertSplit::open(const std::vector<int>& others, std::string& why) {
    using namespace strata::kernels;
    if (others.empty()) { why = "the layer split has no other card"; return false; }
    if ((int) others.size() + 1 > kMaxCards) { why = "more than " + std::to_string(kMaxCards) + " cards"; return false; }
    if (const char* np = std::getenv("STRATA_PEER_NO_P2P"); np != nullptr && std::atoi(np) != 0) { why = "STRATA_PEER_NO_P2P is set"; return false; }
    if (max_t_ < 1 || k_ < 1 || n_expert_ < 1) { why = "an unknown routing shape"; return false; }
    if (table_.d_res == nullptr || table_.h_res == nullptr || table_.cache_base == nullptr || table_.blob <= 0) { why = "no expert slots on this card"; return false; }
    for (int d : others)
        if (!peer_access(home_, d) || !peer_access(d, home_)) {
            why = "cards " + std::to_string(home_) + " and " + std::to_string(d) + " cannot copy to each other directly";
            return false;
        }
    const int cards = (int) others.size() + 1;
    n_embd_ = layers_[0].L.n_embd;
    n_ff_ = layers_[0].L.n_ff;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const Layer& ly = layers_[i];
        if (ly.L.bytes == 0 || ly.L.had_block != 0 || ly.L.gu_nib || ly.L.d_signs != nullptr || ly.L.n_embd != n_embd_ || ly.L.n_ff != n_ff_ ||
            n_embd_ % 32 != 0 || n_ff_ % 32 != 0) {
            why = "layer " + std::to_string(ly.l) + " has an expert format this does not divide";
            return false;
        }
        for (int e = 0; e < n_expert_; ++e)
            if (table_.h_res[ly.l * n_expert_ + e] < 0) { why = "layer " + std::to_string(ly.l) + " has an expert outside VRAM"; return false; }
        by_l_[ly.l] = (int) i;
    }

    {   // the copies: one block per other card, made by whoever asks first
        static std::map<const void*, std::weak_ptr<Shared>> registry;
        const std::lock_guard<std::mutex> lock(registry_mutex());
        const void* key = table_.h_res + layers_[0].l * n_expert_;
        shared_ = registry[key].lock();
        if (shared_ != nullptr && shared_->cards.size() != others.size()) { why = "another user divides these layers differently"; return false; }
        if (shared_ == nullptr) {
            auto s = std::make_shared<Shared>();
            for (int c = 1; c < cards; ++c) {
                size_t need = 0;
                for (const Layer& ly : layers_)
                    for (int e = c; e < n_expert_; e += cards) need += up256(ly.L.bytes);
                const int dev = others[(size_t) c - 1];
                std::vector<unsigned long long> tab(layers_.size() * (size_t) n_expert_, 0ull);
                Shared::Card card;
                card.dev = dev;
                {
                    const OnDev on(dev);
                    size_t free_b = 0, total_b = 0;
                    ck(cudaMemGetInfo(&free_b, &total_b), "memory");
                    if (free_b < need + kRoom || cudaMalloc(&card.base, need) != cudaSuccess) {
                        (void) cudaGetLastError();
                        why = "not enough memory on card " + std::to_string(dev) + " (" + std::to_string(free_b >> 20) + " MiB free, " +
                              std::to_string(need >> 20) + " MiB and " + std::to_string(kRoom >> 20) + " MiB of room needed)";
                        return false;
                    }
                    s->cards.push_back(card);   // (freed with `s` from here on)
                    ck(cudaMalloc((void**) &s->cards.back().tab, tab.size() * sizeof(unsigned long long)), "tables");
                }
                size_t at = 0;
                for (size_t i = 0; i < layers_.size(); ++i)
                    for (int e = c; e < n_expert_; e += cards) {
                        const int slot = table_.h_res[layers_[i].l * n_expert_ + e];
                        const uint8_t* from = table_.cache_base +
                                              (table_.slot_off_h != nullptr ? (size_t) table_.slot_off_h[slot] : (size_t) slot * (size_t) table_.blob);
                        uint8_t* to = (uint8_t*) card.base + at;
                        ck(cudaMemcpyPeer(to, dev, from, home_, layers_[i].L.bytes), "copying an expert");
                        tab[i * (size_t) n_expert_ + (size_t) e] = (unsigned long long) to;
                        at += up256(layers_[i].L.bytes);
                    }
                {
                    const OnDev on(dev);
                    ck(cudaMemcpy(s->cards.back().tab, tab.data(), tab.size() * sizeof(unsigned long long), cudaMemcpyHostToDevice), "tables");
                }
                s->card_bytes = std::max(s->card_bytes, need);
            }
            registry[key] = s;
            shared_ = s;
        }
    }

    const int cap = max_t_ * k_, rows = rows_for(max_t_);
    const size_t block = (size_t) rows * (size_t) n_embd_ * sizeof(float);
    const size_t scratch = native_expert_scratch_bytes(cap, n_ff_);
    const size_t xq_bytes = (size_t) max_t_ * (size_t) (n_embd_ / 32) * 36;
    ck(cudaEventCreateWithFlags(&in_, cudaEventDisableTiming), "event");
    ck(cudaMalloc((void**) &plan_, kPlanInts * sizeof(int32_t)), "buffers");
    ck(cudaMalloc((void**) &where_, (size_t) others.size() * (size_t) rows * sizeof(int32_t)), "buffers");
    ck(cudaMalloc(&scratch_, scratch), "buffers");
    peers_.resize(others.size());
    for (size_t i = 0; i < others.size(); ++i) {
        Peer& p = peers_[i];
        p.dev = others[i];
        ck(cudaMalloc((void**) &p.land, block), "buffers");
        const OnDev on(p.dev);
        ck(cudaStreamCreateWithFlags(&p.stream, cudaStreamNonBlocking), "stream");
        ck(cudaEventCreateWithFlags(&p.done, cudaEventDisableTiming), "event");
        ck(cudaMalloc(&p.xq, xq_bytes), "buffers");
        ck(cudaMalloc((void**) &p.plan, kPlanInts * sizeof(int32_t)), "buffers");
        ck(cudaMalloc(&p.scratch, scratch), "buffers");
        // (a row for every entry, though only `rows` come back: no launch can write past it whatever it does with unused rows)
        ck(cudaMalloc((void**) &p.out, (size_t) cap * (size_t) n_embd_ * sizeof(float)), "buffers");
    }
    return true;
}

bool ExpertSplit::takes(int64_t l, int n) const {
    if (n < 1 || n > max_t_ || by_l_.find(l) == by_l_.end()) return false;
    return shared_->divide[n];
}

void ExpertSplit::record(int64_t l, const int32_t* ids, const void* xq, float* out, int n, cudaStream_t cs) {
    run(by_l_.at(l), true, ids, xq, out, n, cs);
}

void ExpertSplit::run(int li, bool divide, const int32_t* ids, const void* xq, float* out, int n, cudaStream_t cs) {
    const Layer& ly = layers_[(size_t) li];
    const int cap = n * k_, cards = (int) peers_.size() + 1;
    const int rows = divide ? rows_for(n) : 0;   // 0: every expert stays with the owner
    XsPlan pl;
    pl.n = cap; pl.k = k_; pl.n_expert = n_expert_; pl.cards = cards; pl.rows = rows;
    if (divide) {
        ck(cudaEventRecord(in_, cs), "start");
        const size_t xq_bytes = (size_t) n * (size_t) (n_embd_ / 32) * 36;
        for (size_t i = 0; i < peers_.size(); ++i) {
            Peer& p = peers_[i];
            const OnDev on(p.dev);
            ck(cudaStreamWaitEvent(p.stream, in_, 0), "start");
            ck(cudaMemcpyAsync(p.xq, xq, xq_bytes, cudaMemcpyDeviceToDevice, p.stream), "sending the input");
            XsPlan q = pl;
            q.ids = ids;   // a few bytes, read from the owner's card directly: one copy fewer
            q.me = (int) i + 1; q.plan = p.plan;
            q.tab = shared_->cards[i].tab + (size_t) li * (size_t) n_expert_;
            xs_plan<<<1, kM, 0, p.stream>>>(q);
            ck(cudaGetLastError(), "planning");
            grouped(ly.L, p.plan, cap, p.xq, p.scratch, p.out, p.stream);
            ck(cudaMemcpyAsync(p.land, p.out, (size_t) rows * (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToDevice, p.stream),
               "returning the rows");
            ck(cudaEventRecord(p.done, p.stream), "end");
        }
    }
    pl.ids = ids; pl.me = 0; pl.plan = plan_; pl.where = where_;
    pl.res = table_.d_res + ly.l * n_expert_; pl.cache_base = table_.cache_base; pl.slot_off = table_.slot_off_d; pl.blob = table_.blob;
    xs_plan<<<1, kM, 0, cs>>>(pl);
    ck(cudaGetLastError(), "planning");
    grouped(ly.L, plan_, cap, xq, scratch_, out, cs);
    if (!divide) return;
    XsPlace pc;
    pc.where = where_; pc.rows = rows; pc.others = (int) peers_.size(); pc.n_embd = (int) n_embd_; pc.out = out;
    for (size_t i = 0; i < peers_.size(); ++i) {
        pc.land[i] = peers_[i].land;
        ck(cudaStreamWaitEvent(cs, peers_[i].done, 0), "end");
    }
    const long long cells = (long long) pc.others * rows * n_embd_;
    xs_place<<<(unsigned) ((cells + 255) / 256), 256, 0, cs>>>(pc);
    ck(cudaGetLastError(), "placing the rows");
}

// Every expert of every layer through the kernels, against the window's own plan and launch on the owner's slots, bit by bit;
// then shared and one-sided routings for every token count; then a chain of layers is timed whole and divided.
bool ExpertSplit::check(const std::string& name, std::string& why) {
    using namespace strata::kernels;
    Shared& sh = *shared_;
    static std::mutex check_mutex;
    const std::lock_guard<std::mutex> lock(check_mutex);
    if (sh.checked_t >= max_t_) return true;   // (a user with wider windows runs it again)
    const int T = max_t_, cap = T * k_, cards = (int) peers_.size() + 1, timed = std::min(T, 4);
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
    const size_t cells = (size_t) cap * (size_t) n_embd_;
    const size_t ref_ints = 12 * (size_t) cap + 64;   // the window's plan block: counts | start | dst | tok | ptr | ptr2 | start2
    float* const x = (float*) m.get((size_t) T * (size_t) n_embd_ * sizeof(float));
    void* const xq = m.get((size_t) T * (size_t) (n_embd_ / 32) * 36);
    int32_t* const ids = (int32_t*) m.get((size_t) cap * sizeof(int32_t));
    int32_t* const ref = (int32_t*) m.get(kChain * ref_ints * sizeof(int32_t));
    void* const ref_scratch = m.get(native_expert_scratch_bytes(cap, n_ff_));
    float* const y = (float*) m.get(cells * sizeof(float));
    std::vector<float> hx((size_t) T * (size_t) n_embd_), one(cells), two(cells);
    std::vector<int32_t> hid((size_t) cap);
    uint32_t r = 2463534242u;   // xorshift: fixed inputs, the same at every start
    auto next = [&r] { r ^= r << 13; r ^= r >> 17; r ^= r << 5; return r; };
    for (float& v : hx) v = (float) ((int32_t) next()) / 2147483648.0f;
    ck(cudaMemcpy(x, hx.data(), hx.size() * sizeof(float), cudaMemcpyHostToDevice), "check input");
    quantize_q8_1_rows(x, T, n_embd_, xq, m.cs);
    ck(cudaStreamSynchronize(m.cs), "check input");

    // the window's own way: its plan on the owner's slots, one launch
    auto whole_plan = [&](int li, int n, int32_t* plan) {
        resident_plan(ids, n * k_, k_, table_.d_res + layers_[(size_t) li].l * n_expert_, n_expert_, table_.cache_base, table_.slot_off_d,
                      table_.blob, plan, (long long) cap, nullptr, 0, m.cs, nullptr);
    };
    auto whole_run = [&](int li, int n, const int32_t* plan, float* out) {
        const long long ptr_off = ((4 + ((long long) cap + 1) + 2 * (long long) cap) + 1) & ~1ll;
        native_expert_grouped(layers_[(size_t) li].L, (const unsigned long long*) (plan + ptr_off), plan + 4, plan, plan + 4 + cap + 1,
                              plan + 4 + cap + 1 + cap, (int64_t) n * k_, (int64_t) n * k_, xq, ref_scratch, out, m.cs, 0);
    };
    auto send_ids = [&](int n) {
        ck(cudaMemcpy(ids, hid.data(), (size_t) n * (size_t) k_ * sizeof(int32_t), cudaMemcpyHostToDevice), "check ids");
    };
    auto same = [&](int li, int n, const char* what) {
        const size_t used = (size_t) n * (size_t) k_ * (size_t) n_embd_;
        send_ids(n);
        ck(cudaMemsetAsync(y, 0xff, used * sizeof(float), m.cs), "check");
        whole_plan(li, n, ref);
        whole_run(li, n, ref, y);
        ck(cudaStreamSynchronize(m.cs), "check run");
        ck(cudaMemcpy(one.data(), y, used * sizeof(float), cudaMemcpyDeviceToHost), "check output");
        ck(cudaMemsetAsync(y, 0xff, used * sizeof(float), m.cs), "check");
        run(li, true, ids, xq, y, n, m.cs);
        ck(cudaStreamSynchronize(m.cs), "check run");
        ck(cudaMemcpy(two.data(), y, used * sizeof(float), cudaMemcpyDeviceToHost), "check output");
        if (std::memcmp(one.data(), two.data(), used * sizeof(float)) == 0) return true;
        why = "layer " + std::to_string(layers_[(size_t) li].l) + " differs from the whole launch (" + std::to_string(n) + " tokens, " + what + ")";
        return false;
    };
    // k distinct experts of `pool` (a list of expert numbers) for each of n tokens
    auto draw = [&](int n, const std::vector<int32_t>& pool) {
        std::vector<int32_t> p = pool;
        for (int t = 0; t < n; ++t)
            for (int j = 0; j < k_; ++j) {
                const size_t pick = (size_t) j + (size_t) (next() % (uint32_t) (p.size() - (size_t) j));
                std::swap(p[(size_t) j], p[pick]);
                hid[(size_t) t * (size_t) k_ + (size_t) j] = p[(size_t) j];
            }
    };
    std::vector<int32_t> every((size_t) n_expert_), few, one_class;
    for (int e = 0; e < n_expert_; ++e) every[(size_t) e] = e;
    for (int e = 0; e < n_expert_ && (int) few.size() < k_ + k_ / 2 + 1; e += 3) few.push_back(e);
    for (int e = 1; e < n_expert_; e += cards) one_class.push_back(e);
    if ((int) few.size() < k_ || (int) one_class.size() < k_ || n_expert_ < cap) { why = "too few experts"; return false; }
    for (size_t li = 0; li < layers_.size(); ++li) {
        std::vector<int32_t> order = every;   // each expert once: its copy against the owner's slot
        for (size_t i = order.size() - 1; i > 0; --i) std::swap(order[i], order[(size_t) (next() % (uint32_t) (i + 1))]);
        for (int at = 0; at < n_expert_; at += cap) {
            const int from = std::min(at, n_expert_ - cap);
            for (int i = 0; i < cap; ++i) hid[(size_t) i] = order[(size_t) (from + i)];
            if (!same((int) li, T, "every expert")) return false;
        }
        for (int n = 1; n <= T; ++n) {
            draw(n, few);
            if (!same((int) li, n, "shared experts")) return false;
            draw(n, one_class);
            if (!same((int) li, n, "one card's experts")) return false;
            draw(n, every);
            if (!same((int) li, n, "a usual routing")) return false;
        }
    }

    std::string times;
    bool any = false;
    constexpr int kRoutings = 3;   // a routing can fall well or badly for the cards: the mean of a few
    for (int n = 1; n <= timed; ++n) {
      double sum[2] = {0, 0};
      for (int routing = 0; routing < kRoutings; ++routing) {
        draw(n, every);
        send_ids(n);
        for (int c = 0; c < kChain; ++c) whole_plan(c % (int) layers_.size(), n, ref + (size_t) c * ref_ints);
        ck(cudaStreamSynchronize(m.cs), "check");
        double us[2] = {1e9, 1e9};
        for (int divide = 0; divide < 2; ++divide) {
            ck(cudaStreamBeginCapture(m.cs, cudaStreamCaptureModeThreadLocal), "check capture");
            std::string failed;
            try {
                for (int c = 0; c < kChain; ++c) {
                    const int li = c % (int) layers_.size();
                    if (divide) run(li, true, ids, xq, y, n, m.cs);
                    else whole_run(li, n, ref + (size_t) c * ref_ints, y);
                }
            } catch (const std::exception& e) { failed = e.what(); }
            cudaGraph_t gr = nullptr;
            const cudaError_t ce = cudaStreamEndCapture(m.cs, &gr);
            const cudaError_t ie = failed.empty() && ce == cudaSuccess ? cudaGraphInstantiate(&m.exec, gr, 0) : ce;
            if (gr) (void) cudaGraphDestroy(gr);
            if (!failed.empty()) { why = failed; return false; }
            ck(ie, "check capture");
            for (int j = 0; j < 8; ++j) {
                const auto t0 = std::chrono::steady_clock::now();
                ck(cudaGraphLaunch(m.exec, m.cs), "check launch");
                ck(cudaStreamSynchronize(m.cs), "check launch");
                const double d = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kChain;
                if (j > 1) us[divide] = std::min(us[divide], d);
            }
            ck(cudaGraphExecDestroy(m.exec), "check");
            m.exec = nullptr;
        }
        sum[0] += us[0]; sum[1] += us[1];
      }
        const double us[2] = {sum[0] / kRoutings, sum[1] / kRoutings};
        sh.divide[n] = us[1] <= 0.97 * us[0];
        any = any || sh.divide[n];
        char b[96];
        std::snprintf(b, sizeof b, "%s %d: %.0f -> %.0f%s", n > 1 ? "," : "", n, us[0], us[1], sh.divide[n] ? "" : " (kept whole)");
        times += b;
    }
    for (int n = timed + 1; n <= kM; ++n) sh.divide[n] = sh.divide[timed];
    if (!any) { why = "dividing them gains nothing; us a layer by tokens" + times; return false; }
    sh.checked_t = max_t_;
    std::fprintf(stderr, "strata: STRATA_MOE_SPLIT: %s: the experts of %zu layers on %d cards, rows identical, up to %zu MiB on each other card; "
                         "us a layer by tokens%s\n", name.c_str(), layers_.size(), cards, sh.card_bytes >> 20, times.c_str());
    return true;
}

}  // namespace strata::core
#endif
