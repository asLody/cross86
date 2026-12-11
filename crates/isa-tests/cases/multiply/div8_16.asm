; Test 8-bit and 16-bit DIV/IDIV instructions.
; Covers: div_rm8, idiv_rm8, div_rm16, idiv_rm16

[expect.reg]
rax = 0xffffffffffffffdf
rcx = 0xfffffffffffffef2
rdx = 0xfffffffffffffff6
r8  = 0x0000000000000021
r9  = 0x000000000000000a

--------
; div bl: AX=100 / 7 = AL 14, AH 2
mov ax, 100
mov bx, 7
div bl
movzx r8d, ax

; idiv bl: AX=-100 / 7 = AL -14, AH -2
mov ax, -100
idiv bl
movsx rcx, ax

; div bx: DX:AX = 1000 / 30 = AX 33, DX 10
mov dx, 0
mov ax, 1000
mov bx, 30
div bx
movzx r8d, ax
movzx r9d, dx

; idiv bx: DX:AX = -1000 / 30 = AX -33, DX -10
mov dx, -1
mov ax, -1000
idiv bx
movsx rax, ax
movsx rdx, dx
hlt
