; Test legacy decimal-adjust instructions in x86 mode.
; Covers: daa, das, aaa, aas, aam_imm8, aad_imm8, salc

@guest_mode x86
@stack

[init.reg]
rdi = 0x10010000
rsp = 0x10001000
rflags = 0x202

[init.map]
0x10010000 = rw, 4096

[expect.mem]
0x10010000 = 01 11
0x10010002 = 42 04
0x10010004 = 88 95
0x10010006 = 09 04
0x10010008 = 08 01 11
0x1001000B = 05 00 00
0x1001000E = 03 00 11
0x10010011 = 05 00 00
0x10010014 = 02 04 00
0x10010017 = 06 02 04
0x1001001A = 39 00 04
0x1001001D = 19 00 00
0x10010020 = FF 45
0x10010022 = 00 44

--------
; DAA: taken path (both +6 and +0x60)
mov al, 0x8F
add al, 0x0C
daa
mov [edi + 0x00], al
pushfd
pop ecx
and ecx, 0xD5
mov [edi + 0x01], cl

; DAA: no-adjust path
mov al, 0x42
mov ah, 0x00
sahf
daa
mov [edi + 0x02], al
pushfd
pop ecx
and ecx, 0xD5
mov [edi + 0x03], cl

; DAS: taken path (both -6 and -0x60)
mov al, 0x35
sub al, 0x47
das
mov [edi + 0x04], al
pushfd
pop ecx
and ecx, 0xD5
mov [edi + 0x05], cl

; DAS: no-adjust path
mov al, 0x09
mov ah, 0x00
sahf
das
mov [edi + 0x06], al
pushfd
pop ecx
and ecx, 0xD5
mov [edi + 0x07], cl

; AAA: taken path
mov ax, 0x0009
add al, 0x09
aaa
mov [edi + 0x08], ax
pushfd
pop ecx
and ecx, 0x11
mov [edi + 0x0A], cl

; AAA: no-adjust path
mov ax, 0x0005
mov ah, 0x00
sahf
aaa
mov [edi + 0x0B], ax
pushfd
pop ecx
and ecx, 0x11
mov [edi + 0x0D], cl

; AAS: taken path
mov ax, 0x0102
sub al, 0x09
aas
mov [edi + 0x0E], ax
pushfd
pop ecx
and ecx, 0x11
mov [edi + 0x10], cl

; AAS: no-adjust path
mov ax, 0x0005
mov ah, 0x00
sahf
aas
mov [edi + 0x11], ax
pushfd
pop ecx
and ecx, 0x11
mov [edi + 0x13], cl

; AAM default base 10
mov al, 42
aam
mov [edi + 0x14], ax
pushfd
pop ecx
and ecx, 0xC4
mov [edi + 0x16], cl

; AAM custom base 7
mov al, 20
aam 7
mov [edi + 0x17], ax
pushfd
pop ecx
and ecx, 0xC4
mov [edi + 0x19], cl

; AAD default base 10
mov ax, 0x0507
aad
mov [edi + 0x1A], ax
pushfd
pop ecx
and ecx, 0xC4
mov [edi + 0x1C], cl

; AAD custom base 7
mov ax, 0x0304
aad 7
mov [edi + 0x1D], ax
pushfd
pop ecx
and ecx, 0xC4
mov [edi + 0x1F], cl

; SALC: preserve flags, CF=1 -> AL=0xFF
mov ah, 0x44
sahf
stc
salc
mov [edi + 0x20], al
pushfd
pop ecx
and ecx, 0xD5
mov [edi + 0x21], cl

; SALC: preserve flags, CF=0 -> AL=0x00
mov ah, 0x44
sahf
clc
salc
mov [edi + 0x22], al
pushfd
pop ecx
and ecx, 0xD5
mov [edi + 0x23], cl

hlt
