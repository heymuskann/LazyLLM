from .supplier import MemUMemory, Mem0Memory, PowerMemMemory, SupermemoryMemory
from .base import LazyLLMMemoryBase
from typing import Optional
import threading
import lazyllm
from lazyllm import globals


def _api_key(source: str) -> Optional[str]:
    try:
        return lazyllm.config[f'{source}_api_key']
    except KeyError:
        # A supplier without an API key setting, such as a local one, isn't picked by its key.
        return None


class Memory():
    SUPPLIERS = {'memu': MemUMemory,
                 'mem0': Mem0Memory,
                 'powermem': PowerMemMemory,
                 'supermemory': SupermemoryMemory}

    def __new__(cls, source: Optional[str] = None, *args, **kwargs) -> LazyLLMMemoryBase:
        if source is None:
            for source in Memory.SUPPLIERS.keys():
                if _api_key(source): break
            else:
                env_names = [f'LAZYLLM_{name.upper()}_API_KEY' for name in Memory.SUPPLIERS
                             if _api_key(name) is not None]
                raise ValueError(f'No memory supplier found, please set one of {", ".join(env_names)}')
        return cls.SUPPLIERS[source](*args, **kwargs)


_hook_memory: Optional[LazyLLMMemoryBase] = None
_hook_lock = threading.Lock()


def memory_hook(query, *inputs, **kw):
    global _hook_memory
    with _hook_lock:
        # One memory serves every hooked call, so its client, what it already saved and an outage pause carry over.
        if _hook_memory is None: _hook_memory = Memory()
        m = _hook_memory
    output = yield
    m.add(query, output, user_id=globals.get('user_id'), agent_id=globals.get('agent_id'))
