// include/strata/core/expert_split.hpp - STRATA_MOE_SPLIT (opt-in, CUDA, a layer split with every expert in VRAM): the
// other cards of the split compute a share of a layer's routed experts, and the finished rows come back into the layer's own
// buffer.
//
// The card that runs the layer keeps every expert. Each other card holds a copy of the experts whose number falls in its class
// (expert % cards). A window sends the activations out once; every card reads the routed ids, computes the experts of its
// class, and one block of rows per card comes back. The buffer then holds exactly what the undivided launch writes, row by row, so the
// combine and the rest of the layer stay as they are.
//
//   STRATA_MOE_SPLIT=1          on, for the windows of one request
//   STRATA_MOE_SPLIT_BATCH=1    the windows of several requests too
//   STRATA_MOE_SPLIT_SPARE=n    rows each other card returns beyond an even share (default 2; the owner computes the rest)
//
// At the start every expert's copy is checked through the kernels against the owner's slot, bit by bit, and the divided launch
// is timed against the whole one for 1 to 4 tokens. A token count that gains nothing stays on one card. Any difference, or a
// card with less than 1 GiB left after its copies, leaves the whole feature off for that stage.
#pragma once

#include "strata/core/head_split.hpp"

#if defined(STRATA_HAVE_HEAD_SPLIT)
#define STRATA_HAVE_EXPERT_SPLIT 1

#include "strata/kernels/iq_kernels.hpp"

#include <map>

namespace strata::core {

class ExpertSplit {
public:
    static constexpr int kMaxCards = 5, kMaxEntries = 64;

    /// The owner's expert slots, as the window's own plan reads them (verify.hpp's VerifyHits).
    struct Table {
        const int32_t* d_res = nullptr;                    ///< device [n_layers * n_expert]: slot or -1
        const int32_t* h_res = nullptr;                    ///< the same on the host
        const uint8_t* cache_base = nullptr;               ///< slot 0
        const unsigned long long* slot_off_d = nullptr;    ///< device per-slot offsets (null: slot * blob)
        const uint64_t* slot_off_h = nullptr;              ///< the same on the host
        long long blob = 0;
    };
    struct Layer {
        int64_t l = 0;
        strata::kernels::NativeExpertLayout L;
    };

    static bool asked();          // the switch is on
    static bool batch_on();       // the windows of several requests too

    /// Null with one log line when something is in the way. The slots live on the current device and must outlive this object.
    static std::unique_ptr<ExpertSplit> make(std::vector<Layer> layers, const Table& table, int n_expert, int k, int max_t,
                                             const std::string& name);
    ~ExpertSplit();
    ExpertSplit(const ExpertSplit&) = delete;
    ExpertSplit& operator=(const ExpertSplit&) = delete;

    /// Layer `l`'s experts are worth dividing for `n` tokens.
    bool takes(int64_t l, int n) const;
    /// Records layer `l`'s routed experts: `ids` [n * k] as the router wrote them, `xq` the q8_1 image of the n activations,
    /// `out` [n * k][n_embd]. Complete once `cs` gets past this point.
    void record(int64_t l, const int32_t* ids, const void* xq, float* out, int n, cudaStream_t cs);

private:
    struct Shared;
    struct Peer {
        int dev = -1;
        void* xq = nullptr;
        int32_t* plan = nullptr;
        void* scratch = nullptr;
        float* out = nullptr;       // on this card
        float* land = nullptr;      // its block on the owner's card
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
    };
    ExpertSplit() = default;
    bool open(const std::vector<int>& others, std::string& why);
    bool check(const std::string& name, std::string& why);
    int rows_for(int n) const;
    void run(int li, bool divide, const int32_t* ids, const void* xq, float* out, int n, cudaStream_t cs);

    std::vector<Layer> layers_;
    std::map<int64_t, int> by_l_;
    Table table_;
    int n_expert_ = 0, k_ = 0, max_t_ = 0, home_ = -1, spare_ = 2;
    int64_t n_embd_ = 0, n_ff_ = 0;
    cudaEvent_t in_ = nullptr;
    int32_t* plan_ = nullptr;       // the owner's own plan
    int32_t* where_ = nullptr;      // [other card][row]: the entry each returned row belongs to, -1 = none
    void* scratch_ = nullptr;
    std::vector<Peer> peers_;
    std::shared_ptr<Shared> shared_;
};

}  // namespace strata::core
#endif
