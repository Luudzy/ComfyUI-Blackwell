#include <cstdio>
#include <cstdlib>
#include <cuda_runtime.h>

__global__ void probe_architecture(int* arch) {
#ifdef __CUDA_ARCH__
    *arch = __CUDA_ARCH__;
#else
    *arch = 0;
#endif
}

static void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(EXIT_FAILURE);
    }
}

int main() {
    cudaDeviceProp device{};
    check(cudaGetDeviceProperties(&device, 0));
    if (device.major != 12 || device.minor != 0) {
        std::fprintf(stderr, "Expected SM120, found SM%d%d\n", device.major, device.minor);
        return EXIT_FAILURE;
    }

    int* device_arch = nullptr;
    int arch = 0;
    check(cudaMalloc(&device_arch, sizeof(int)));
    probe_architecture<<<1, 1>>>(device_arch);
    check(cudaGetLastError());
    check(cudaMemcpy(&arch, device_arch, sizeof(int), cudaMemcpyDeviceToHost));
    check(cudaFree(device_arch));
    std::printf("%s compiled_arch=%d\n", device.name, arch);
    return arch == 1200 ? EXIT_SUCCESS : EXIT_FAILURE;
}
