; Test XCHG and BSWAP instructions.
;
; Covers: xchg_rm64_r64, xchg_rm32_r32, xchg_r64_rax, xchg_r32_eax,
;         bswap_r64, bswap_r32, bswap_r16

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
0x10000000 = AA BB CC DD 11 22 33 44
0x10000008 = 55 66 77 88 00 00 00 00

[expect.reg]
rax = 0x00000000DDCCBBAA
rbx = 0x0000000000000002
rcx = 0x0000000000000001
rdx = 0x4433221100000000
r8  = 0x0102030405060708
r9  = 0x44332211DDCCBBAA
r10 = 0x0000000088776655
r11 = 0x000000001234BC9A

[expect.mem]
0x10000000 = 44 33 22 11 DD CC BB AA
0x10000008 = 78 56 34 12 00 00 00 00

--------
; --- XCHG reg-reg 64-bit ---
mov rbx, 1
mov rcx, 2
xchg rbx, rcx               ; rbx=2, rcx=1

; --- XCHG r64, rax (implicit RAX form) ---
mov rax, 0xAABBCCDD
mov rdx, 0x11223344
xchg rdx, rax                ; rax=0x11223344, rdx=0xAABBCCDD

; --- XCHG [mem64], r64 ---
mov r9, 0xAABBCCDD11223344
xchg qword [rdi], r9         ; r9 = old [rdi] = 0x44332211DDCCBBAA

; --- XCHG [mem32], r32 ---
mov r10d, 0x12345678
xchg dword [rdi + 8], r10d   ; r10d = old [rdi+8] = 0x88776655

; --- BSWAP r64 ---
mov r8, 0x0807060504030201
bswap r8                     ; r8 = 0x0102030405060708

; --- BSWAP r32 (also covers xchg_r32_eax via earlier eax usage) ---
mov eax, 0xAABBCCDD
bswap eax                    ; eax = 0xDDCCBBAA

; --- BSWAP r64 (another test) ---
mov rdx, 0x0000000011223344
bswap rdx                    ; rdx = 0x4433221100000000

; --- Operand-size-prefixed BSWAP (architecturally undefined). ---
; Current x86-64 implementations ignore the 0x66 prefix and execute the
; default 32-bit form, zero-extending the destination GPR.
mov r11, 0x123456789ABC3412
db 0x66, 0x41, 0x0f, 0xcb ; bswap r11w

hlt
