; RDPID returns the modeled IA32_TSC_AUX value and preserves flags.
; Covers: rdpid_r32, rdpid_r64

[init.reg]
rax = 0x12345678
rcx = 0xDEADBEEF
r8 = 0x0123456789ABCDEF

[expect.reg]
rax = 0x12345678
rcx = 0
r8 = 0
r10 = 0
r11 = 0

--------
cmp eax, eax
stc
pushfq
pop r9
rdpid ecx
pushfq
pop r10
xor r10, r9

cmp eax, eax
stc
pushfq
pop r9
rdpid r8
pushfq
pop r11
xor r11, r9
hlt
