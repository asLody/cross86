; Signed 128-by-64 division must preserve the CQO dividend on the slow edge.
; Reduced from cairo_surface_map_to_image in Steam's CEF process.

[expect.reg]
rax = 0xffffffffffffffec
rdx = 0xfffffffffff55800
r9  = 0x000000000012de00

--------
mov rax, -25427968
mov rdx, 0x1122334455667788
cqo
mov r9, 0x12de00
idiv r9
hlt
