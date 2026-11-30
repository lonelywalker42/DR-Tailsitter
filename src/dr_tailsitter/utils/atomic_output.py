"""中文说明：Windows读取句柄短暂阻止rename时的有界原子替换。"""
import os
from time import monotonic,sleep

def replace_with_retry(source,target,timeout_s=.4):
    deadline=monotonic()+timeout_s
    while True:
        try:
            os.replace(source,target)
            return
        except PermissionError as error:
            if os.name!="nt" or getattr(error,"winerror",None) not in (5,32,33) or monotonic()>=deadline:
                raise
            sleep(.01)
