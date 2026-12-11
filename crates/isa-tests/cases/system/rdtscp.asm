; RDTSCP returns the virtual IA32_TSC_AUX value and preserves flags.
; The timestamp itself is intentionally not checked.
; Covers: rdtscp

[init.reg]
rax = 0x12345678
rcx = 0xDEADBEEF
rdx = 0x87654321

[expect.reg]
rcx = 0
r9 = 0

--------
cmp eax, eax
stc
pushfq
pop r8
rdtscp
pushfq
pop r9
xor r9, r8
hlt
