; Test 64-bit DIV and IDIV instructions.
;
; Covers: div_rm64, idiv_rm64 (fast path + 128-bit slow path)

[init.reg]
rdi = 0x10000000

[init.map]
0x10000000 = rw, 4096

[init.mem]
; qword 7 at [rdi]
0x10000000 = 07 00 00 00 00 00 00 00
; qword 3 at [rdi+8]
0x10000008 = 03 00 00 00 00 00 00 00

[expect.reg]
rax = 0x1000000000000000
rbx = 0x0000000000000007
rcx = 0x5555555555555555
rdx = 0x0000000000000000
r8  = 0x0000000000000002
r9  = 0x0000000000000010

--------
; === Unsigned DIV r64 (fast path: RDX==0) ===

; 42 / 7 = 6 rem 0
xor rdx, rdx
mov rax, 42
mov rbx, 7
div rbx              ; RAX=6, RDX=0

; 6 / 4 = 1 rem 2
xor rdx, rdx
mov rcx, 4
div rcx              ; RAX=1, RDX=2
mov r8, rdx          ; r8 = 2

; === Unsigned DIV [mem64] (fast path) ===

; 100 / 7 = 14 rem 2
xor rdx, rdx
mov rax, 100
div qword [rdi]      ; divisor=7, RAX=14, RDX=2

; 14 / 3 = 4 rem 2
xor rdx, rdx
div qword [rdi + 8]  ; divisor=3, RAX=4, RDX=2

; === Large unsigned DIV (fast path) ===

; 0xFFFFFFFFFFFFFFFF / 5 = 0x3333333333333333 rem 0
xor rdx, rdx
mov rax, -1          ; 0xFFFFFFFFFFFFFFFF
mov r9, 5
div r9               ; RAX=0x3333333333333333, RDX=0

; === 128-bit unsigned DIV (slow path: RDX != 0) ===

; 0x1:0x0000000000000000 / 3 = 0x5555555555555555 rem 1
mov rdx, 1
mov rax, 0
mov rcx, 3
div rcx              ; RAX=0x5555555555555555, RDX=1
mov rcx, rax         ; rcx = 0x5555555555555555

; === Signed IDIV r64 (fast path: RDX==sign_ext(RAX)) ===

; -17 / 5 = -3 rem -2
mov rax, -17
cqo                  ; RDX = sign_extend(RAX)
mov r9, 5
idiv r9              ; RAX=-3, RDX=-2

; === Signed IDIV [mem64] (fast path) ===

; 21 / 7 = 3 rem 0
xor rdx, rdx
mov rax, 21
idiv qword [rdi]     ; divisor=7, RAX=3, RDX=0

; -15 / 3 = -5 rem 0
mov rax, -15
cqo
idiv qword [rdi + 8] ; divisor=3, RAX=-5, RDX=0

; === 128-bit signed IDIV (slow path: RDX != sign_ext(RAX)) ===

; 0x0000000000000001:0x0000000000000000 / 0x10 = 0x1000000000000000 rem 0
mov rdx, 1
xor rax, rax
mov r9, 0x10
div r9               ; unsigned: RAX=0x1000000000000000, RDX=0
; r8 = 2 (saved earlier)
; rcx = 0x5555555555555555 (saved earlier)
; rbx = 7 (unchanged)

hlt
