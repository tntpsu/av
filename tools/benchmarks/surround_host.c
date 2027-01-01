/* Read-only macOS counters for the private editor run. Sample the specified child only. */
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>
#include <mach/mach.h>
#include <libproc.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <unistd.h>

static int usage(io_object_t accelerator) {
    CFDictionaryRef metrics = IORegistryEntryCreateCFProperty(accelerator,
        CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0);
    if (!metrics) return -1;
    CFNumberRef load = CFDictionaryGetValue(metrics, CFSTR("Device Utilization %"));
    int pct = -1;
    if (load && CFGetTypeID(load) == CFNumberGetTypeID())
        CFNumberGetValue(load, kCFNumberIntType, &pct);
    CFRelease(metrics);
    return pct;
}

int main(int argc, char **argv) {
    if (argc != 2 || atoi(argv[1]) < 1) return 2;
    const pid_t pid = atoi(argv[1]);
    io_object_t device = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
    if (!device) return 3;
    puts("utc_ms,user,system,idle,nice,gpu_pct,pressure,swapout_pages,editor_bytes,editor_cpu_ticks");
    for (int i=0; i<1800 && getppid()!=1; i++) {
        struct rusage_info_v2 info = {0};
        if (proc_pid_rusage(pid, RUSAGE_INFO_V2, (rusage_info_t *)&info)) break;
        host_cpu_load_info_data_t c;
        vm_statistics64_data_t vm;
        mach_msg_type_number_t n = HOST_CPU_LOAD_INFO_COUNT;
        if (host_statistics(mach_host_self(), HOST_CPU_LOAD_INFO, (host_info_t)&c, &n)) return 4;
        n = HOST_VM_INFO64_COUNT;
        if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vm, &n)) return 5;
        int pressure = 0;
        size_t size = sizeof pressure;
        if (sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, NULL, 0)) return 6;
        printf("%llu,%u,%u,%u,%u,%d,%d,%llu,%llu,%llu\n",
            (unsigned long long)(clock_gettime_nsec_np(CLOCK_REALTIME)/1000000),
            c.cpu_ticks[CPU_STATE_USER], c.cpu_ticks[CPU_STATE_SYSTEM], c.cpu_ticks[CPU_STATE_IDLE],
            c.cpu_ticks[CPU_STATE_NICE], usage(device), pressure, (unsigned long long)vm.swapouts,
            (unsigned long long)info.ri_phys_footprint, (unsigned long long)(info.ri_user_time+info.ri_system_time));
        fflush(stdout);
        usleep(250000);
    }
    IOObjectRelease(device);
    return 0;
}
