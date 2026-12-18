#include <cstring>

int llama_server(int argc, char ** argv);
int llama_fit_params(int argc, char ** argv);

int main(int argc, char ** argv) {
    // fork-local: `llama-server fit-params ...` runs llama-fit-params from the one shipped binary,
    // so the app can measure a model's memory at a given context without loading its weights.
    if (argc > 1 && std::strcmp(argv[1], "fit-params") == 0) {
        argv[1] = argv[0];
        return llama_fit_params(argc - 1, argv + 1);
    }
    return llama_server(argc, argv);
}
