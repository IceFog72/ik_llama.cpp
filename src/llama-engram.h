#pragma once

#include "ggml.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

// Reader for a sparse n-gram table (qwen4exp per-layer token embedding) that stays on the file.
// Created only for --engram-cache or --engram-prefetch; without them the stock -dple path runs.
//
// Prefetch: a decode batch's row ids are hashed up front and loaded by background workers one
// ubatch segment at a time, so later ubatches load while earlier ones compute.
//
// Cache: a set-associative cache of raw rows filled by O_DIRECT reads. The graph gets the rows
// already dequantized, so compute never faults on the mapping and the page cache is left to the
// other weights (one 72-byte row would otherwise hold a 4 KiB page).
struct llama_engram_reader {
    struct table_info {
        std::string path;         // file that holds the table
        size_t      file_offset;  // byte offset of row 0 in that file
        ggml_type   type;         // on-file type (not a repacked in-memory type)
        int64_t     ne0;          // values per row
        int64_t     n_rows;
        const void * mapped;      // mapped row 0, used by the madvise prefetch; may be null
    };

    // cache_bytes == 0: no cache. Returns null when neither feature can run on this platform.
    static std::unique_ptr<llama_engram_reader> create(const table_info & info, size_t cache_bytes, bool prefetch);

    ~llama_engram_reader();

    bool caching() const;
    bool prefetching() const;
    int64_t row_dim() const;

    // Starts loading a whole batch of row ids, `segment` ids per ubatch, in ubatch order.
    // Supersedes any earlier job. Returns the job id for wait_requested().
    uint64_t prefetch(std::vector<int32_t> ids, size_t segment);

    // Without the cache: blocks until job `job` has requested ids [0, end) from the page cache.
    // Returns false when the job was superseded, then the caller requests the rows itself.
    bool wait_requested(uint64_t job, size_t end);

    // With the cache: writes the n rows as F32, ne0 values each, to dst.
    void gather(const int32_t * ids, size_t n, float * dst);

    struct impl;
    std::unique_ptr<impl> p;

private:
    llama_engram_reader();
};
