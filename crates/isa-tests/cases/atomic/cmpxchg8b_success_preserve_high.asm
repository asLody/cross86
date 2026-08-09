; Covers: CMPXCHG8B successful compare preserves full RAX and RDX. The W-form
; accumulator fixup must not zero RAX[63:32]/RDX[63:32] on success (x86 leaves
; EDX:EAX unwritten when ZF=1). The aligned case exercises the LSE / ll-sc path;
; the +9 case exercises the unaligned fallback. Both must keep the upper halves.

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
; m64 @ +0 (aligned) and @ +9 (unaligned) both equal EDX:EAX = 0x44444444_22222222
0x10000000 = 22 22 22 22 44 44 44 44 00 22 22 22 22 44 44 44 44

[expect.reg]
r8  = 0x1111111122222222
r9  = 0x3333333344444444
r10 = 0x1111111122222222
r11 = 0x3333333344444444
rax = 0x1111111122222222
rdx = 0x3333333344444444

[expect.mem]
0x10000000 = 66 66 66 66 88 88 88 88 00 66 66 66 66 88 88 88 88

--------
; aligned success (LSE / ll-sc path)
mov rax, 0x1111111122222222
mov rdx, 0x3333333344444444
mov rbx, 0x5555555566666666
mov rcx, 0x7777777788888888
cmpxchg8b [rdi]
mov r8, rax
mov r9, rdx

; unaligned success (fallback path)
mov rax, 0x1111111122222222
mov rdx, 0x3333333344444444
cmpxchg8b [rdi + 9]
mov r10, rax
mov r11, rdx
hlt
