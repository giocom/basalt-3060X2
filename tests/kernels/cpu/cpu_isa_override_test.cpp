// tests/kernels/cpu/cpu_isa_override_test.cpp - BASALT_CPU_ISA forcing: each CTest entry runs this binary
// under one override value (see cmake/tests_prefill_cpu.cmake). The override can only lower the rung the
// probes report, never raise it, so checks are of the form "nothing above the forced rung reports true".
#include "basalt/kernels/cpu/expert_layout.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

namespace cpu = basalt::kernels::cpu;

static int failures = 0;
static void check(bool ok, const char* what) {
    if (!ok) {
        std::printf("FAIL: %s\n", what);
        ++failures;
    }
}

int main() {
    const char* env = std::getenv("BASALT_CPU_ISA");
    const std::string want = env ? env : "";
    const std::string summary = cpu::cpu_isa_summary();
    std::printf("%s\n", summary.c_str());

    const bool avx512 = cpu::cpu_avx512_ok(), avx512nb = cpu::cpu_avx512_novbmi_ok(), avx2 = cpu::cpu_avx2_ok(),
               vnni = cpu::cpu_avxvnni_ok(), vnni8 = cpu::cpu_avxvnni_int8_ok(), avx1 = cpu::cpu_avx1_ok();

    if (want == "scalar") {
        check(cpu::cpu_isa_cap() == 0, "scalar: cap 0");
        check(!avx2 && !avx512 && !avx512nb && !vnni && !vnni8 && !avx1, "scalar: every probe false");
        check(summary.find("BASALT_CPU_ISA=scalar") != std::string::npos, "scalar: summary names the override");
    } else if (want == "avx1") {
        check(cpu::cpu_isa_cap() == 1, "avx1: cap 1");
        check(!avx2 && !avx512 && !avx512nb && !vnni && !vnni8, "avx1: nothing above AVX1 reports true");
    } else if (want == "avx2") {
        check(cpu::cpu_isa_cap() == 2, "avx2: cap 2");
        check(!avx512 && !avx512nb, "avx2: AVX-512 probes false");
        check(!vnni && !vnni8, "avx2: VNNI probes false even on a VNNI host");
    } else if (want == "avx2vnni") {
        check(cpu::cpu_isa_cap() == 2, "avx2vnni: cap 2");
        check(!avx512 && !avx512nb, "avx2vnni: AVX-512 probes false");
    } else if (want == "bogus") {
        check(summary.find("unrecognised") != std::string::npos, "bogus: summary flags the bad value");
        check(cpu::cpu_isa_cap() == 3, "bogus: treated as auto (no cap)");
    } else {   // auto / unset / avx512: the host's own features, and the summary must agree with the probes
        if (!avx2 && !cpu::cpu_neon_ok()) {
            std::printf("SKIP: this CPU lacks AVX2 and NEON\n");
            return 77;
        }
        check(summary.find("avx2=" + std::to_string((int) avx2)) != std::string::npos, "auto: summary avx2 matches probe");
        check(summary.find("avx512=" + std::to_string((int) avx512)) != std::string::npos,
              "auto: summary avx512 matches probe");
        if (want.empty() || want == "auto" || want == "native") {
            check(summary.find("BASALT_CPU_ISA=auto") != std::string::npos, "auto: summary prints BASALT_CPU_ISA=auto");
            check(summary.find("unrecognised") == std::string::npos, "auto: summary does not flag auto as unrecognised");
        }
        check(summary.find(cpu::cpu_name()) != std::string::npos, "auto: summary names the CPU");
    }
    std::printf("cpu_isa_override_test (%s): %d failures\n", want.empty() ? "auto" : want.c_str(), failures);
    return failures ? 1 : 0;
}
