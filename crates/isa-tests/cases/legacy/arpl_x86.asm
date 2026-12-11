; Test ARPL in x86 mode.
; Covers both iced encodings:
;   - o16 arpl ...   -> arpl_rm16_r16
;   - arpl ...       -> arpl_r32m16_r32
; Also covers register/memory destinations and update/no-update paths.

@guest_mode x86
@stack

[init.reg]
rdi = 0x10010000
rsp = 0x10001000
rflags = 0x202

[init.map]
0x10010000 = rw, 4096

[expect.mem]
0x10010000 = 33 12 AA AA 40 00 03 12 AA AA 00 00 F3 AB 40 00 67 55 00 00 33 12 BB BB 40 00 03 12 BB BB 00 00 F3 CD 40 00 67 77 00 00

--------
; o16 register form: update path sets ZF. Other arithmetic flags are undefined.
mov al, 0x7F
add al, 0x01
mov eax, 0xAAAA1230
mov ecx, 0xCCCC0003
o16 arpl ax, cx
mov [edi + 0x00], eax
pushfd
pop edx
and edx, 0x40
mov [edi + 0x04], dx

; o16 register form: no-update path clears ZF.
mov al, 0x01
sub al, 0x01
stc
mov eax, 0xAAAA1203
mov ecx, 0xCCCC0001
o16 arpl ax, cx
mov [edi + 0x06], eax
pushfd
pop edx
and edx, 0x40
mov [edi + 0x0A], dx

; o16 memory form: update path.
mov al, 0x7F
add al, 0x01
mov word [edi + 0x0C], 0xABF0
mov ecx, 0xCCCC0003
o16 arpl word [edi + 0x0C], cx
pushfd
pop edx
and edx, 0x40
mov [edi + 0x0E], dx

; o16 memory form: no-update path.
mov al, 0x01
sub al, 0x01
stc
mov word [edi + 0x10], 0x5567
mov ecx, 0xCCCC0001
o16 arpl word [edi + 0x10], cx
pushfd
pop edx
and edx, 0x40
mov [edi + 0x12], dx

; default register form: update path (32-bit operand-size variant in iced).
mov al, 0x7F
add al, 0x01
mov eax, 0xBBBB1230
mov ecx, 0xDDDD0003
arpl ax, cx
mov [edi + 0x14], eax
pushfd
pop edx
and edx, 0x40
mov [edi + 0x18], dx

; default register form: no-update path.
mov al, 0x01
sub al, 0x01
stc
mov eax, 0xBBBB1203
mov ecx, 0xDDDD0001
arpl ax, cx
mov [edi + 0x1A], eax
pushfd
pop edx
and edx, 0x40
mov [edi + 0x1E], dx

; default memory form: update path.
mov al, 0x7F
add al, 0x01
mov word [edi + 0x20], 0xCDF0
mov ecx, 0xDDDD0003
arpl word [edi + 0x20], cx
pushfd
pop edx
and edx, 0x40
mov [edi + 0x22], dx

; default memory form: no-update path.
mov al, 0x01
sub al, 0x01
stc
mov word [edi + 0x24], 0x7767
mov ecx, 0xDDDD0001
arpl word [edi + 0x24], cx
pushfd
pop edx
and edx, 0x40
mov [edi + 0x26], dx

hlt
