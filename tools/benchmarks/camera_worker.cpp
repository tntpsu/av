// Development probe only. One producer and one consumer, no Unity objects off-thread.
// RGBA32 bottom-up -> top-down JPEG. One pending frame and one result per camera.
#include <turbojpeg.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

using i64 = int64_t;
using namespace std::chrono;

extern "C" i64 camera_now() {
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count();
}

namespace {
constexpr int views = 4;
constexpr int pixels = 640 * 480;
struct Entry {
    std::vector<unsigned char> data;
    i64 seq = -1, origin = 0, queued = 0, started = 0, finished = 0;
    int w = 0, h = 0, size = 0;
    bool valid = false;
};

class Pipeline {
public:
    const bool async;
    const i64 limit;
    std::mutex lock;
    std::condition_variable changed;
    std::array<Entry, views> pending, results;
    Entry input, output;
    std::array<i64, views> previous{-1, -1, -1, -1};
    // submissions, replaced input, replaced output, expired, codec failures, retrieved
    std::array<i64, 6> counts{};
    bool closing = false, stopped = false;
    tjhandle compressor = nullptr;
    std::thread thread;

    Pipeline(bool background, i64 max_age): async(background), limit(max_age) {
        auto bound = tjBufSize(640, 480, TJSAMP_420);
        if (bound == 0 || bound > 4 * pixels) throw std::runtime_error("JPEG bound");
        for (auto& e: pending) e.data.resize(pixels * 4);
        for (auto& e: results) e.data.resize(bound);
        input.data.resize(pixels * 4);
        output.data.resize(bound);
        compressor = tjInitCompress();
        if (!compressor) throw std::runtime_error("JPEG init");
        try {
            if (async) thread = std::thread(&Pipeline::run, this);
        } catch (...) {
            tjDestroy(compressor);
            throw;
        }
    }
    ~Pipeline() {
        finish();
        tjDestroy(compressor);
    }
    void finish() {
        {
            std::lock_guard<std::mutex> hold(lock);
            closing = true;
            if (!async) stopped = true;
            changed.notify_all();
        }
        if (thread.joinable()) thread.join();
    }
    int next(const std::array<Entry, views>& queue) const {
        if (queue[0].valid) return 0;  // front has priority, then oldest auxiliary
        int found = -1;
        for (int i = 1; i < views; ++i)
            if (queue[i].valid && (found < 0 || queue[i].queued < queue[found].queued))
                found = i;
        return found;
    }
    void run() {
        std::unique_lock<std::mutex> hold(lock);
        while (true) {
            changed.wait(hold, [&] { return closing || next(pending) >= 0; });
            int camera = next(pending);
            if (camera < 0) break;
            process(camera, hold);
        }
        stopped = true;
        changed.notify_all();
    }
    void process(int camera, std::unique_lock<std::mutex>& hold) {
        std::swap(pending[camera], input);
        input.valid = false;
        input.started = camera_now();
        if (input.started - input.origin >= limit) {
            ++counts[3];
            return;
        }
        hold.unlock();
        auto* dest = output.data.data();
        unsigned long length = output.data.size();
        int rc = tjCompress2(compressor, input.data.data(), input.w, 0, input.h, TJPF_RGBA,
                             &dest, &length, TJSAMP_420, 85, TJFLAG_NOREALLOC | TJFLAG_BOTTOMUP);
        auto end = camera_now();
        hold.lock();
        if (rc || !length || dest != output.data.data() || length > output.data.size()) {
            ++counts[4];
            return;
        }
        if (end - input.origin >= limit) {
            ++counts[3];
            return;
        }
        if (results[camera].valid) ++counts[2];
        output.seq = input.seq;
        output.origin = input.origin;
        output.queued = input.queued;
        output.started = input.started;
        output.finished = end;
        output.w = input.w;
        output.h = input.h;
        output.size = static_cast<int>(length);
        output.valid = true;
        std::swap(output, results[camera]);
        changed.notify_all();
    }
};
}  // namespace

extern "C" Pipeline* camera_create(int background, i64 age_ns) {
    if ((background != 0 && background != 1) || age_ns <= 0) return nullptr;
    try { return new Pipeline(background, age_ns); }
    catch (...) { return nullptr; }
}

extern "C" int camera_submit(Pipeline* p, int view, i64 seq, i64 origin,
                             const unsigned char* rgba, int n, int w, int h) {
    if (!p || !rgba || view < 0 || view >= views || origin <= 0 || origin > camera_now() ||
        !((w == 640 && h == 480) || (view > 0 && w == 320 && h == 240)) ||
        n != w*h*4) return -1;
    std::unique_lock<std::mutex> hold(p->lock);
    if (p->closing || seq <= p->previous[view]) return -1;
    p->previous[view] = seq;
    ++p->counts[0];
    if (camera_now() - origin >= p->limit) {
        ++p->counts[3];
        return 0;  // stale input never displaces valid pending work
    }
    auto& e = p->pending[view];
    if (e.valid) ++p->counts[1];
    e.origin = origin;
    e.seq = seq;
    e.w = w;
    e.h = h;
    std::memcpy(e.data.data(), rgba, n);
    e.queued = camera_now();
    e.valid = true;
    if (p->async) p->changed.notify_all();
    else p->process(view, hold);  // matched synchronous control
    return 1;
}

// Exactly eight metadata fields. Zero means no result yet, -2 means drained.
extern "C" int camera_take(Pipeline* p, unsigned char* bytes, int capacity, i64* fields, int ms) {
    if (!p || !bytes || !fields || ms < 0 || ms > 500) return -1;
    std::unique_lock<std::mutex> hold(p->lock);
    if (ms) p->changed.wait_for(hold, milliseconds(ms),
                                [&] { return p->stopped || p->next(p->results) >= 0; });
    while (true) {
        int i = p->next(p->results);
        if (i < 0) return p->stopped ? -2 : 0;
        auto& e = p->results[i];
        if (e.size > capacity) return -1;
        e.valid = false;
        if (camera_now() - e.origin >= p->limit) {
            ++p->counts[3];
            continue;
        }
        i64 meta[] = {i, e.seq, e.origin, e.queued, e.started, e.finished, e.w, e.h};
        std::copy(meta, meta + 8, fields);
        std::memcpy(bytes, e.data.data(), e.size);
        ++p->counts[5];
        return e.size;
    }
}
extern "C" void camera_finish(Pipeline* p) { if (p) p->finish(); }
extern "C" void camera_destroy(Pipeline* p, i64* counts) {
    if (!p) return;
    p->finish();
    if (counts) std::copy(p->counts.begin(), p->counts.end(), counts);
    delete p;
}
