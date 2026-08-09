; Reduced from PyDict_SetItem. Both paths compute the same ADD flags before
; reaching a faultable CMP that replaces them. The linear path must keep the
; ADD's PF/AF deferred; a mismatched edge can clone CMP and join afterwards.

mov eax, [rsi]
add eax, 1
jne alternate

join:
cmp qword [rdi+8], 0x00a15b80
jne done
ret

alternate:
mov eax, [rsi]
add eax, 1
je join

done:
ret
