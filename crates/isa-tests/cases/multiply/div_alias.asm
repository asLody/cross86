; Alias coverage for DIV/IDIV where the divisor is the same architectural
; accumulator subregister consumed by the dividend.
;
; Covers: div_rm16, idiv_rm16, div_rm32, idiv_rm32, div_rm64, idiv_rm64

[expect.reg]
r8  = 1
r9  = 1
r10 = 1
r11 = 1
r12 = 1
r13 = 1

--------
xor r8d, r8d
mov dx, 0
mov ax, 17
div ax
cmp ax, 1
sete r8b
cmp dx, 0
sete bl
and r8b, bl

xor r9d, r9d
mov dx, 0
mov ax, 0xfffe
idiv ax
cmp ax, 0x8001
sete r9b
cmp dx, 0
sete bl
and r9b, bl

xor r10d, r10d
mov edx, 0
mov eax, 17
div eax
cmp eax, 1
sete r10b
cmp edx, 0
sete bl
and r10b, bl

xor r11d, r11d
mov edx, 0
mov eax, 0xfffffffe
idiv eax
cmp eax, 0x80000001
sete r11b
cmp edx, 0
sete bl
and r11b, bl

xor r12d, r12d
xor edx, edx
mov rax, 17
div rax
cmp rax, 1
sete r12b
cmp rdx, 0
sete bl
and r12b, bl

xor r13d, r13d
mov rax, -17
cqo
idiv rax
cmp rax, 1
sete r13b
cmp rdx, 0
sete bl
and r13b, bl

hlt
