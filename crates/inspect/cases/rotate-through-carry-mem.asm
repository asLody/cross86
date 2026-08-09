tso = acqrel
features = (none)
--------
rcl byte [rdi], cl
rcr byte [rdi+1], cl
rcl word [rdi+2], 2
rcr word [rdi+4], 2
hlt
