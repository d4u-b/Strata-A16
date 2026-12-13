// include/strata/core/head_split.hpp - STRATA_HEAD_SPLIT (opt-in, CUDA, a layer split): the other cards of the split compute
// a share of an output head's rows, and the finished logits come back into the caller's own buffer.
//
// The card that owns the head keeps ALL of its rows. Each other card gets a copy of one slice and computes it while the owner
// computes the first slice. The logits buffer then holds exactly what the unsplit head writes, so every reader of it (argmax,
// sampling, penalties, log-probs, the NaN guard) stays as it is.
//
//   STRATA_HEAD_SPLIT=main    the main output head
//   STRATA_HEAD_SPLIT=draft   the draft layer's head
//   STRATA_HEAD_SPLIT=all     both (also: 1)
//
// Before use, each one is compared with the unsplit head through a captured graph. It is left off, with one log line, when a bit
// differs, when the cards cannot copy to each other, or when memory is short.
#pragma once

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_SYCL)
#define STRATA_HAVE_HEAD_SPLIT 1

#include <cuda_runtime.h>

#include <memory>
#include <string>
#include <vector>

namespace strata::core {

/// The rows [begin, end) of each of `parts` cards: whole groups of 64 rows, the remainder in the last part.
std::vector<int> head_split_bounds(int rows, int parts);

/// Set once at startup by a layer split: every card of it. Empty (the default) keeps every head whole.
void head_split_set_devices(const std::vector<int>& devices);
const std::vector<int>& head_split_devices();

class HeadSplit {
public:
    /// `what` is "main" or "draft". Null when the switch does not ask for it, there is no second card, or a check failed.
    /// `weights` (rows x row of `type`) lives on the current device and must outlive this object. Users that name the same
    /// `weights` share the slices; buffers, streams and events are each user's own.
    static std::unique_ptr<HeadSplit> make(const char* what, int type, const void* weights, int n_in, int n_out, int max_t);
    ~HeadSplit();
    HeadSplit(const HeadSplit&) = delete;
    HeadSplit& operator=(const HeadSplit&) = delete;

    int max_t() const { return max_t_; }
    /// Records (or runs) the head on `T` columns of q8_1 activations: logits[T][n_out], complete and in order once `cs` gets
    /// past this point. `xil` (may be null) is the scratch of the interleaved copy. Throws as native_mmvq does.
    void record(const void* xq, void* xil, float* logits, int T, cudaStream_t cs);

private:
    struct Slices;
    struct Peer {
        int dev = -1, begin = 0, rows = 0;
        const void* weights = nullptr;
        void* xq = nullptr;
        void* xil = nullptr;
        float* logits = nullptr;
        cudaStream_t stream = nullptr;
        cudaEvent_t done = nullptr;
    };
    HeadSplit() = default;
    bool open(const void* weights, std::string& why);
    bool check(const char* what, std::string& why);
    void whole(const void* xq, void* xil, float* logits, int T, cudaStream_t cs) const;

    int type_ = 0, n_in_ = 0, n_out_ = 0, max_t_ = 0, home_ = -1, home_rows_ = 0;
    const void* weights_ = nullptr;
    cudaEvent_t in_ = nullptr;
    float* packed_ = nullptr;   // the owner's rows of several columns
    std::vector<Peer> peers_;
    std::shared_ptr<Slices> slices_;
};

}  // namespace strata::core
#endif
