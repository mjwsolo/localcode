// Link with server-context and the server's static dependencies. No model needed.
#include "server-common.h"
#include <filesystem>
#include <numeric>
#include <stdexcept>

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    const std::string path = argv[1];
    llama_tokens ids(20000);
    std::iota(ids.begin(), ids.end(), 0);
    server_tokens text(ids, false);
    if (text.save_prefix_tokens(path) != 80012 || text.save_prefix_tokens(path) != 0) {
        throw std::runtime_error("token size or exclusive creation failed");
    }
    server_tokens mixed({7, 8, LLAMA_TOKEN_NULL, 9}, true);
    if (mixed.save_prefix_tokens(path + ".media") != 20) {
        throw std::runtime_error("text prefix crossed a media boundary");
    }
    std::filesystem::remove(path + ".media");
}
