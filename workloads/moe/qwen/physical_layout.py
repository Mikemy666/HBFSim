"""Plane projection for the native dense preloaded image starting at LPN 0.

Mirrors HbfController::mapping_vpn_for_lpn and stack_local_plane. Never use
after any HBF write/remapping, for displaced image origins, or general FTL state.
"""

def mix64(value):
    mask=(1<<64)-1
    value=(value+0x9E3779B97F4A7C15)&mask
    value=((value^(value>>30))*0xBF58476D1CE4E5B9)&mask
    value=((value^(value>>27))*0x94D049BB133111EB)&mask
    return value^(value>>31)


def plane_pages(address,size,*,page_bytes=4096,stacks=4,planes_per_stack=256,entries=512):
    """Return page-read counts by flat physical plane for a logical extent."""
    if address<0 or size<=0:raise ValueError('positive logical extent required')
    import numpy as np
    lpn=np.arange(address//page_bytes,(address+size-1)//page_bytes+1,dtype=np.int64)
    stripe=lpn//stacks
    # Cache per-round rotations across a multi-page expert rather than per page.
    group=stripe//entries;rounds=stripe//planes_per_stack
    rotations=np.asarray([mix64(i)%stacks for i in range(int(group.min()),int(group.max())+1)])
    plane_rotations=np.asarray([mix64(i)%planes_per_stack for i in range(int(rounds.min()),int(rounds.max())+1)])
    stack=(lpn%stacks+rotations[group-group.min()])%stacks
    plane=(stripe%planes_per_stack+plane_rotations[rounds-rounds.min()])%planes_per_stack
    return np.bincount(stack*planes_per_stack+plane,minlength=stacks*planes_per_stack)
