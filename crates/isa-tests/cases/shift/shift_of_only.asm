; Test OF-only live paths for SHL/SHR/SAR.
;
; Covers:
;   - SHL/SHR immediate count=1 with OF as the only live flag
;   - SHL/SHR CL count=1 with OF as the only live flag
;   - SAR immediate/CL count=1 keeping OF cleared
;   - 8/16/32/64-bit ordinary shift helpers

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[expect.reg]
rdi = 0x10000000

[expect.mem]
0x10000000 = 01 01 01 01 00 01 01 01 01 00

--------
; Immediate count=1.
mov al, 0x40
shl al, 1
seto byte [rdi + 0]

mov ax, 0x8000
shr ax, 1
seto byte [rdi + 1]

mov eax, 0x40000000
shl eax, 1
seto byte [rdi + 2]

mov rax, 0x8000000000000000
shr rax, 1
seto byte [rdi + 3]

mov eax, 0x80000000
sar eax, 1
seto byte [rdi + 4]

; CL count=1.
mov ecx, 1
mov al, 0x40
shl al, cl
seto byte [rdi + 5]

mov ecx, 1
mov ax, 0x8000
shr ax, cl
seto byte [rdi + 6]

mov ecx, 1
mov eax, 0x40000000
shl eax, cl
seto byte [rdi + 7]

mov ecx, 1
mov rax, 0x8000000000000000
shr rax, cl
seto byte [rdi + 8]

mov ecx, 1
mov eax, 0x80000000
sar eax, cl
seto byte [rdi + 9]

hlt
