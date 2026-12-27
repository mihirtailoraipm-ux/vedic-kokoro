#include "server-realtime.h"
#include "vedic-audio.h"

int llama_server(int argc, char ** argv);

int main(int argc, char ** argv) {
    if (!vedic_kokoro_verify_vedic_llama_runtime()) {
        return 1;
    }
    if (!vedic_duplex_extract_cli_args(argc, argv)) {
        return 1;
    }
    return llama_server(argc, argv);
}
