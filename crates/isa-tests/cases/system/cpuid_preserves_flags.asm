; CPUID must preserve EFLAGS across the helper call.
; Covers: cpuid

@guest_mode x86_64
@stack

[init.reg]
rflags = 0x200
rax = 0x1234
rcx = 0x5678

[expect.reg]
rax = 0x4600
rbx = 0
rdx = 0
rflags = 0x246

[expect.exit]
tag = syscall

--------
cmp eax, eax
cpuid
lahf
syscall
