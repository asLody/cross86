; Legacy SSE/SSE2 scalar float->int conversion coverage.
; Covers:
;   cvttss2si r32, xmmm32
;   cvttss2si r64, xmmm32
;   cvttsd2si r32, xmmm64
;   cvttsd2si r64, xmmm64
;   cvtss2si r32, xmmm32
;   cvtss2si r64, xmmm32
;   cvtsd2si r32, xmmm64
;   cvtsd2si r64, xmmm64

@stack
@check_all

[init.reg]
rbp = 0x10010000
rax = 0xffffffffffffffff
rcx = 0xffffffffffffffff
rdx = 0xffffffffffffffff
rsi = 0xffffffffffffffff
rdi = 0xffffffffffffffff
r8 = 0xffffffffffffffff
r9 = 0xffffffffffffffff
r10 = 0xffffffffffffffff
r11 = 0xffffffffffffffff
r12 = 0xffffffffffffffff
r13 = 0xffffffffffffffff
r14 = 0xffffffffffffffff
r15 = 0xffffffffffffffff
mxcsr = 0x00001f80

[init.map]
0x10010000 = rw, 16384

[init.mem]
0x10010000 = u32:0x7fc00000
0x10010004 = u32:0x7f800000
0x10010008 = u32:0x40700000
0x1001000c = u32:0xc0700000
0x10010018 = u64:0x7ff8000000000000
0x10010020 = u64:0x7ff0000000000000
0x10010028 = u64:0x4004000000000000
0x10010030 = u64:0xc00e000000000000
0x10010080 = u32:0x00001f80
0x10010084 = u32:0x00003f80
0x10010088 = u32:0x00005f80
0x1001008c = u32:0x00007f80

[expect.reg]
rax = 0x0000000080000000
rbx = 0x8000000000000000
rcx = 0x0000000000000003
rdx = 0xfffffffffffffffd
rsi = 0x0000000080000000
rdi = 0x8000000000000000
r8 = 0x0000000000000002
r9 = 0xfffffffffffffffd
r10 = 0x0000000000000004
r11 = 0x0000000000000003
r12 = 0x00000000fffffffd
r13 = 0xfffffffffffffffd
r14 = 0x8000000000000000
r15 = 0x0000000080000000
; Fast FP preserves conversion results but omits masked exception status.
mxcsr = 0x00001f80

--------
movss xmm0, [rbp + 0x00]
cvttss2si eax, xmm0

cvttss2si rbx, dword [rbp + 0x04]
cvttss2si ecx, dword [rbp + 0x08]

movss xmm1, [rbp + 0x0c]
cvttss2si rdx, xmm1

movsd xmm2, [rbp + 0x20]
cvttsd2si esi, qword [rbp + 0x18]
cvttsd2si rdi, xmm2
cvttsd2si r8d, qword [rbp + 0x28]

movsd xmm3, [rbp + 0x30]
cvttsd2si r9, xmm3

ldmxcsr [rbp + 0x80]
cvtss2si r10d, dword [rbp + 0x08]

ldmxcsr [rbp + 0x84]
cvtss2si r11, dword [rbp + 0x08]

ldmxcsr [rbp + 0x88]
cvtsd2si r12d, qword [rbp + 0x30]

ldmxcsr [rbp + 0x8c]
cvtsd2si r13, qword [rbp + 0x30]

ldmxcsr [rbp + 0x80]
cvtsd2si r14, qword [rbp + 0x20]
cvtss2si r15d, dword [rbp + 0x00]
hlt
