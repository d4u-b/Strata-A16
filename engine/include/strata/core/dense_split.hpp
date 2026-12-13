// include/strata/core/dense_split.hpp - STRATA_DENSE_SPLIT (opt-in, CUDA, a layer split): the other cards of the split compute
// a share of the rows of a layer's large matrices, and the finished rows come back into the layer's own buffers.
//
// The card that runs the layer keeps all of every matrix. Each other card holds a copy of one slice. Matrices that read the same
// input form a group: the input goes out once, every card computes its rows of all of them, and one block per card comes back.
// Every buffer then holds exactly what the undivided matrices write, so the rest of the layer stays as it is.
//
//   STRATA_DENSE_SPLIT=in     the matrices that read a mixer's input (GDN: q/k/v and gate; QSA: q, k, v)
//   STRATA_DENSE_SPLIT=all    these and the mixers' output matrices (also: 1)
//   STRATA_DENSE_SPLIT_BATCH=0    one request only: the windows of several requests keep whole matrices
//   STRATA_DENSE_SPLIT_VIA=copy|direct    how rows come back (a copy / written by the other card's kernel); unset: the faster
//
// At the start every group is compared bit by bit with the undivided matrices, and each kind of group is timed for 1 to 4 columns
// both ways. A column count that gains nothing stays on one card. Any difference leaves the whole feature off for that stage.
#pragma once

#include "strata/core/head_split.hpp"

#if defined(STRATA_HAVE_HEAD_SPLIT)
#define STRATA_HAVE_DENSE_SPLIT 1

#include <array>
#include <map>

namespace strata::core {

class DenseSplit {
public:
    struct Mat { int type = 0; const void* w = nullptr; int n_out = 0; };
    struct Group { int kind = 0; int n_in = 0; std::vector<Mat> mats; };   // at most kMaxMats matrices; `kind`: the same shapes
    static constexpr int kMaxMats = 3, kMaxCards = 5, kKinds = 4;

    static bool asked();          // the switch names something to divide
    static bool asked_out();      // the output matrices too
    static bool batch_on();       // the windows of several requests too

    /// Null with one log line when something is in the way. All weights live on the current device and must outlive this object.
    /// Users that name the same groups share the slices and the check's verdict.
    static std::unique_ptr<DenseSplit> make(std::vector<Group> groups, int max_t, const std::string& name);
    ~DenseSplit();
    DenseSplit(const DenseSplit&) = delete;
    DenseSplit& operator=(const DenseSplit&) = delete;

    /// The group whose first matrix is `w` is worth dividing for `T` columns.
    bool takes(const void* w, int T) const;
    /// Records the group of `w`: out[m][t][n_out] for each of its matrices, complete once `cs` gets past this point. `il_ready`
    /// as in the caller: `xil` already holds the interleaved copy of `xq` (set when this call writes it).
    void record(const void* w, const void* xq, void* xil, bool& il_ready, float* const* out, int T, cudaStream_t cs);

private:
    enum Via : int { kWhole = 0, kCopy = 1, kDirect = 2 };
    struct Shared;
    struct Peer {
        int dev = -1;
        void* xq = nullptr;
        void* xil = nullptr;
        float* out = nullptr;       // on this card (kCopy)
        float* land = nullptr;      // its block on the owner's card
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
    };
    DenseSplit() = default;
    bool open(const std::vector<int>& others, std::string& why);
    bool check(const std::string& name, std::string& why);
    void run(int g, Via via, const void* xq, void* xil, bool& il_ready, float* const* out, int T, cudaStream_t cs);

    std::vector<Group> groups_;
    std::map<const void*, int> by_w_;
    int max_t_ = 0, home_ = -1;
    int64_t max_rows_ = 0;          // of one group, all matrices
    int max_in_ = 0;
    cudaEvent_t in_ = nullptr;
    float* packed_ = nullptr;       // the owner's own rows of several columns
    std::vector<Peer> peers_;
    std::shared_ptr<Shared> shared_;
};

}  // namespace strata::core
#endif
