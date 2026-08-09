; Test PUSHAW/PUSHAD and POPAW/POPAD legacy stack semantics.
; Covers: pushaw, pushad, popaw, popad

@guest_mode x86
@stack

[init.reg]
rsp = 0x10001000

[init.map]
0x10010000 = rw, 4096

[expect.reg]
rax = 0x00000000AAAA3344
rcx = 0x00000000BBBB7788
rdx = 0x00000000CCCCBBCC
rbx = 0x00000000DDDDFF00
rbp = 0x00000000EEEE4567
rsi = 0x00000000FFFFCDEF
rdi = 0x0000000012343210
rsp = 0x0000000010001000

[expect.mem]
0x10010000 = 10 32 54 76 EF CD AB 89 67 45 23 01 00 10 00 10 00 FF EE DD CC BB AA 99 88 77 66 55 44 33 22 11
0x10010020 = 10 32 EF CD 67 45 00 10 00 FF CC BB 88 77 44 33

--------
; PUSHAD / POPAD keep full 32-bit register values and restore ESP by skipping
; the stored original-ESP slot.
mov eax, 0x11223344
mov ecx, 0x55667788
mov edx, 0x99AABBCC
mov ebx, 0xDDEEFF00
mov ebp, 0x01234567
mov esi, 0x89ABCDEF
mov edi, 0x76543210
pushad

mov eax, [esp + 0x00]
mov [0x10010000], eax
mov eax, [esp + 0x04]
mov [0x10010004], eax
mov eax, [esp + 0x08]
mov [0x10010008], eax
mov eax, [esp + 0x0C]
mov [0x1001000C], eax
mov eax, [esp + 0x10]
mov [0x10010010], eax
mov eax, [esp + 0x14]
mov [0x10010014], eax
mov eax, [esp + 0x18]
mov [0x10010018], eax
mov eax, [esp + 0x1C]
mov [0x1001001C], eax

mov eax, 0
mov ecx, 0
mov edx, 0
mov ebx, 0
mov ebp, 0
mov esi, 0
mov edi, 0
popad

; PUSHAW / POPAW only restore the low 16 bits of the GPRs.
mov eax, 0x11223344
mov ecx, 0x55667788
mov edx, 0x99AABBCC
mov ebx, 0xDDEEFF00
mov ebp, 0x01234567
mov esi, 0x89ABCDEF
mov edi, 0x76543210
pushaw

mov ax, [esp + 0x00]
mov [0x10010020], ax
mov ax, [esp + 0x02]
mov [0x10010022], ax
mov ax, [esp + 0x04]
mov [0x10010024], ax
mov ax, [esp + 0x06]
mov [0x10010026], ax
mov ax, [esp + 0x08]
mov [0x10010028], ax
mov ax, [esp + 0x0A]
mov [0x1001002A], ax
mov ax, [esp + 0x0C]
mov [0x1001002C], ax
mov ax, [esp + 0x0E]
mov [0x1001002E], ax

mov eax, 0xAAAA0000
mov ecx, 0xBBBB0000
mov edx, 0xCCCC0000
mov ebx, 0xDDDD0000
mov ebp, 0xEEEE0000
mov esi, 0xFFFF0000
mov edi, 0x12340000
popaw

hlt
