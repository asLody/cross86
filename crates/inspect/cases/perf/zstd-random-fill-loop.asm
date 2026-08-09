; Reduced from /usr/bin/zstd 1.5.7 file offsets 0xcda6b..0xcdaf2.
; The loop updates a stack-local PRNG state and fills an output span from an
; 8 KiB stack table. It stresses large negative RBP displacements, indexed
; stack loads, precise-fault flag recovery, and an internal JNE backedge.

call setup
mov edx, eax
lea esi, [rax + r11]
mov rax, [rbp - 0x2070]
add rdx, r11
cmp rdx, [rbp - 0x2068]
cmovae esi, r9d
lea rdx, [r11 + rax]
lea rcx, [rsi + rax]
cmp r11, rsi
jae done

fill:
imul eax, dword [rbp - 0x2044], 0x9e3779b1
add rdx, 1
xor eax, 0x85ebca77
rol eax, 13
mov dword [rbp - 0x2044], eax
shr eax, 5
and eax, 0x1fff
movzx eax, byte [rbp + rax - 0x2040]
mov byte [rdx - 1], al
cmp rcx, rdx
jne fill

done:
ret

setup:
xor eax, eax
ret
