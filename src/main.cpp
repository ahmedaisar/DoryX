#include "doryx/backend.hpp"

#include <iostream>
#include <string_view>

int main(const int argc, char** argv) {
    if (argc > 1 && std::string_view{argv[1]} == "--version") {
        std::cout << "DoryX 0.1.0\n";
        return 0;
    }
    if (argc > 1 && std::string_view{argv[1]} == "--list-backends") {
        std::cout << "none (no inference backend is enabled yet)\n";
        return 0;
    }
    std::cout << "DoryX 0.1.0 — Dory inference research scaffold\n"
              << "No inference backend is enabled. See docs/development.md.\n";
    return 0;
}
