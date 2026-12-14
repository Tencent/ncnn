// Copyright 2026 Tencent
// SPDX-License-Identifier: BSD-3-Clause

#include <stdint.h>
#include <stdlib.h>

extern void initialise_monitor_handles(void);
extern void __libc_init_array(void);
extern int main(void);

// The test image is linked without the default newlib startup files.
void* __dso_handle;

void _init(void)
{
}

void _fini(void)
{
}

void reset_handler(void)
{
    // Enable CP10 and CP11 for floating point and MVE before running constructors.
    *(volatile uint32_t*)0xe000ed88 |= 0xf << 20;
    __asm__ volatile("dsb\nisb" ::
                         : "memory");

    // QEMU loads the ELF segments, including initialized data and zero-filled bss.
    initialise_monitor_handles();
    __libc_init_array();
    exit(main());
}

// The vector table starts in ITCM. Use the first 256 MiB of DDR for the test image, heap and stack.
const uintptr_t vectors[] __attribute__((section(".vectors"), used)) = {0x70000000, (uintptr_t)reset_handler};
