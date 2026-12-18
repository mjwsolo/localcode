// Standalone scheduler test. Link with server-context and the server's static dependencies.
#include "server-slot-sched.h"
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <stdexcept>

static void check(bool ok, const char * message) {
    if (!ok) throw std::runtime_error(message);
}

int main() {
    namespace fs = std::filesystem;
    auto dir = fs::temp_directory_path() / ("lc-reserve-" + std::to_string(ggml_time_us()));
    check(fs::create_directory(dir), "temporary folder");
    server_prompt_disk_cache disk;
    disk.dir = dir.string();
    disk.limit_size = 100;
    disk.keep_free = 100;
    uint64_t available = 140;
    disk.free_space = [&]() { return available; };
    const auto path = disk.new_path();
    std::ofstream(path) << std::string(50, 'x');
    disk.entries.push_back({path, {}, 50});
    check(!disk.reserve(110) && fs::exists(path), "oversize save evicted a reusable chat");
    available = 80;
    check(!disk.reserve(40) && fs::exists(path), "ignored existing free-space deficit");
    available = 140;
    check(!disk.reserve(80), "assumed deleted bytes were returned to the volume");
    check(!fs::exists(path), "LRU did not remove old state");
    check(disk.reserve(40), "exact fit at floor");
    fs::remove(dir);
    std::puts("disk reserve checks passed");
}
